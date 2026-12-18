"""
Evaluate past AI predictions against actual prices 5 trading days later.

Automatically grades saved daily predictions in data/summary/*_ai_signals.csv
as Correct, Wrong, or Pending, tracks per-model win rates (Model 1 Trend,
Model 3 Broker, Master, and High-Confidence >=60%), and diagnoses why Wrong
picks missed.
Outputs:
  - data/latest/accuracy_log.csv
  - data/latest/accuracy_summary.json
"""

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from .features import compute_features, load_local_repo_data

logger = logging.getLogger(__name__)

TARGET_RETURN = 0.02  # +2.0% over 5 trading days
HORIZON_DAYS = 5
TOP_PER_MODEL = 10


def _diagnose_failure(
    sym: str,
    pred_date: str,
    eval_date: str,
    d_idx: int,
    target_idx: int,
    trading_dates: List[str],
    actual_ret_pct: float,
    combined_score: Optional[float],
    broker_prob: Optional[float],
    idx_lookup: Dict[str, float],
    feat_lookup: Dict[Tuple[str, str], Dict[str, float]],
) -> Tuple[str, List[str]]:
    """Diagnose why a Wrong prediction missed +2% over 5 trading days."""
    reasons: List[str] = []
    tags: List[str] = []

    idx_then = idx_lookup.get(pred_date)
    idx_later = idx_lookup.get(eval_date)
    if idx_then and idx_later and idx_then > 0:
        idx_ret = ((idx_later - idx_then) / idx_then) * 100.0
        if idx_ret <= -1.0:
            reasons.append(f"Market fell ({idx_ret:+.1f}%)")
            tags.append("Market fell >=1%")

    if broker_prob is None:
        reasons.append("No broker data (Model 1 only)")
        tags.append("No broker data")
    if combined_score is not None and combined_score < 50.0:
        reasons.append(f"Low AI score ({combined_score:.0f}%)")
        tags.append("Low AI score (<50%)")

    f_then = feat_lookup.get((pred_date, sym), {})
    prior_5d = f_then.get("ret_5d")
    if prior_5d is not None and pd.notna(prior_5d) and prior_5d >= 0.06:
        reasons.append(f"Pulled back after +{prior_5d * 100:.1f}% run")
        tags.append("Overbought pullback")

    vol_then = f_then.get("volume")
    if vol_then and vol_then > 0:
        later_vols = [
            feat_lookup.get((trading_dates[k], sym), {}).get("volume")
            for k in range(d_idx + 1, min(target_idx + 1, len(trading_dates)))
        ]
        valid_vols = [v for v in later_vols if v is not None and pd.notna(v)]
        if valid_vols:
            avg_later_vol = sum(valid_vols) / len(valid_vols)
            if avg_later_vol < 0.6 * vol_then:
                reasons.append("Volume dried up")
                tags.append("Volume dried up")

    later_imbs = [
        feat_lookup.get((trading_dates[k], sym), {}).get("fs_buyer_seller_imbalance")
        for k in range(d_idx + 1, min(target_idx + 1, len(trading_dates)))
    ]
    valid_imbs = [v for v in later_imbs if v is not None and pd.notna(v)]
    if valid_imbs and (sum(valid_imbs) / len(valid_imbs)) < -0.05:
        reasons.append("Broker selling pressure")
        tags.append("Broker selling pressure")

    if 0.0 <= actual_ret_pct <= 2.0:
        reasons.append(f"Flat/small gain ({actual_ret_pct:+.1f}%)")
        tags.append("Flat (<+2% target)")
    elif not reasons:
        reasons.append("Price drifted down with no clear spike")
        tags.append("Normal stock noise")

    return "; ".join(reasons[:3]), tags


def _select_model_picks(day_df: pd.DataFrame) -> pd.DataFrame:
    """
    Select top picks from each model (Combined, Model 3 Broker, Master, Model 1 Trend,
    plus any >=55% signal) and tag each row with picked_by.
    """
    if day_df.empty:
        return day_df

    picks_map: Dict[str, List[str]] = {}

    def _mark(sub: pd.DataFrame, label: str):
        for sym in sub["symbol"].astype(str):
            picks_map.setdefault(sym, [])
            if label not in picks_map[sym]:
                picks_map[sym].append(label)

    _mark(day_df.sort_values("combined_score", ascending=False).head(TOP_PER_MODEL), "Combined")
    if "broker_up_prob" in day_df.columns and day_df["broker_up_prob"].notna().any():
        _mark(day_df[day_df["broker_up_prob"].notna()].sort_values("broker_up_prob", ascending=False).head(TOP_PER_MODEL), "Broker")
        _mark(day_df[day_df["broker_up_prob"] >= 55.0], "Broker")
    if "master_up_prob" in day_df.columns and day_df["master_up_prob"].notna().any():
        _mark(day_df[day_df["master_up_prob"].notna()].sort_values("master_up_prob", ascending=False).head(TOP_PER_MODEL), "Master")
        _mark(day_df[day_df["master_up_prob"] >= 55.0], "Master")
    if "trend_up_prob" in day_df.columns and day_df["trend_up_prob"].notna().any():
        _mark(day_df[day_df["trend_up_prob"].notna()].sort_values("trend_up_prob", ascending=False).head(TOP_PER_MODEL), "Trend")

    selected = day_df[day_df["symbol"].astype(str).isin(picks_map.keys())].copy()
    selected["picked_by"] = selected["symbol"].astype(str).map(lambda s: ", ".join(picks_map.get(s, [])))
    return selected


def _grade_predictions_frame(
    preds_df: pd.DataFrame,
    price_lookup: Dict[Tuple[str, str], float],
    idx_lookup: Dict[str, float],
    feat_lookup: Dict[Tuple[str, str], Dict[str, float]],
    trading_dates: List[str],
    date_to_idx: Dict[str, int],
    tracking_mode: str,
) -> Tuple[List[Dict], Counter]:
    """Compare a prediction DataFrame against actual closes 5 trading days later."""
    rows: List[Dict] = []
    mistake_counts: Counter = Counter()
    if preds_df.empty:
        return rows, mistake_counts

    latest_known_date = trading_dates[-1] if trading_dates else None

    for _, r in preds_df.iterrows():
        pred_date = str(r["date"])[:10]
        sym = str(r["symbol"]).strip().upper()
        close_then = pd.to_numeric(r.get("close"), errors="coerce")
        if pd.isna(close_then) or close_then <= 0:
            continue

        d_idx = date_to_idx.get(pred_date)
        if d_idx is None:
            continue

        target_idx = d_idx + HORIZON_DAYS
        if target_idx < len(trading_dates):
            eval_date = trading_dates[target_idx]
            close_later = price_lookup.get((eval_date, sym))
            days_elapsed = HORIZON_DAYS
            if close_later is None:
                for k in range(target_idx + 1, min(target_idx + 4, len(trading_dates))):
                    alt_date = trading_dates[k]
                    alt_price = price_lookup.get((alt_date, sym))
                    if alt_price is not None:
                        eval_date = alt_date
                        close_later = alt_price
                        days_elapsed = k - d_idx
                        break
        else:
            eval_date = latest_known_date
            close_later = price_lookup.get((latest_known_date, sym)) if latest_known_date else None
            days_elapsed = (len(trading_dates) - 1) - d_idx

        actual_ret_pct: Optional[float] = None
        if close_later is not None and close_later > 0:
            actual_ret_pct = round(((close_later - float(close_then)) / float(close_then)) * 100.0, 2)

        trend_prob = round(float(r["trend_up_prob"]), 1) if pd.notna(r.get("trend_up_prob")) else None
        broker_prob = round(float(r["broker_up_prob"]), 1) if pd.notna(r.get("broker_up_prob")) else None
        master_prob = round(float(r["master_up_prob"]), 1) if pd.notna(r.get("master_up_prob")) else None
        comb_score = round(float(r["combined_score"]), 1) if pd.notna(r.get("combined_score")) else None

        failure_reason = ""
        if target_idx < len(trading_dates) and actual_ret_pct is not None:
            if (actual_ret_pct / 100.0) > TARGET_RETURN:
                status = "Correct"
            else:
                status = "Wrong"
                failure_reason, tags = _diagnose_failure(
                    sym=sym,
                    pred_date=pred_date,
                    eval_date=eval_date or "",
                    d_idx=d_idx,
                    target_idx=target_idx,
                    trading_dates=trading_dates,
                    actual_ret_pct=actual_ret_pct,
                    combined_score=comb_score,
                    broker_prob=broker_prob,
                    idx_lookup=idx_lookup,
                    feat_lookup=feat_lookup,
                )
                mistake_counts.update(tags)
        elif target_idx < len(trading_dates) and actual_ret_pct is None:
            status = "No Trade"
        else:
            status = "Pending"

        rows.append({
            "tracking_mode": tracking_mode,
            "pred_date": pred_date,
            "eval_date": eval_date or "",
            "days_elapsed": int(days_elapsed),
            "symbol": sym,
            "sector": str(r.get("sector", "Unknown")),
            "picked_by": str(r.get("picked_by", "Combined")),
            "price_then": round(float(close_then), 2),
            "price_later": round(float(close_later), 2) if close_later is not None else None,
            "actual_return_pct": actual_ret_pct,
            "trend_up_prob": trend_prob,
            "broker_up_prob": broker_prob,
            "master_up_prob": master_prob,
            "combined_score": comb_score,
            "behavior_group": str(r.get("behavior_group", "")),
            "status": status,
            "failure_reason": failure_reason,
        })
    return rows, mistake_counts


def _summarize_subset(sub: pd.DataFrame, mistakes: Optional[Counter] = None) -> Dict:
    if sub.empty:
        return {
            "total": 0, "resolved": 0, "pending": 0,
            "correct": 0, "wrong": 0, "win_rate_pct": None, "avg_return_pct": None,
            "mistake_breakdown": {},
        }
    resolved = sub[sub["status"].isin(["Correct", "Wrong"])]
    correct = int((resolved["status"] == "Correct").sum())
    wrong = int((resolved["status"] == "Wrong").sum())
    pending = int((sub["status"] == "Pending").sum())
    win_rate = round((correct / len(resolved)) * 100.0, 1) if len(resolved) > 0 else None
    avg_ret = round(float(resolved["actual_return_pct"].mean()), 2) if len(resolved) > 0 else None
    return {
        "total": int(len(sub)),
        "resolved": int(len(resolved)),
        "pending": pending,
        "correct": correct,
        "wrong": wrong,
        "win_rate_pct": win_rate,
        "avg_return_pct": avg_ret,
        "mistake_breakdown": dict(mistakes.most_common()) if mistakes else {},
    }


def _summarize_by_model(sub: pd.DataFrame) -> Dict[str, Dict]:
    """Compute separate win rates for Combined, Model 3 Broker, Master, Model 1 Trend, and >=55%/60%."""
    if sub.empty:
        return {}
    pb = sub["picked_by"].astype(str)
    has_high_conf = (
        (pd.to_numeric(sub["broker_up_prob"], errors="coerce") >= 55.0)
        | (pd.to_numeric(sub["master_up_prob"], errors="coerce") >= 55.0)
        | (pd.to_numeric(sub["combined_score"], errors="coerce") >= 55.0)
    )
    return {
        "combined": _summarize_subset(sub[pb.str.contains("Combined", na=False)]),
        "broker_model": _summarize_subset(sub[pb.str.contains("Broker", na=False)]),
        "master_model": _summarize_subset(sub[pb.str.contains("Master", na=False)]),
        "trend_model": _summarize_subset(sub[pb.str.contains("Trend", na=False)]),
        "high_conf_55": _summarize_subset(sub[has_high_conf]),
    }


def evaluate_predictions(
    models_dir: Path = Path("models"),
    data_dir: Path = Path("data"),
) -> Dict:
    """Evaluate all saved live predictions + recent 2026 out-of-sample picks."""
    ohlc_tail = pd.read_csv(models_dir / "history_tail.csv.gz") if (models_dir / "history_tail.csv.gz").exists() else pd.DataFrame()
    idx_tail = pd.read_csv(models_dir / "index_tail.csv.gz") if (models_dir / "index_tail.csv.gz").exists() else pd.DataFrame()
    broker_tail = pd.read_csv(models_dir / "broker_tail.csv.gz") if (models_dir / "broker_tail.csv.gz").exists() else pd.DataFrame()

    local_ohlc, local_idx, local_fs, sector_map = load_local_repo_data(data_dir)
    ohlc_all = pd.concat([ohlc_tail, local_ohlc], ignore_index=True) if not local_ohlc.empty else ohlc_tail

    if ohlc_all.empty:
        return {}

    ohlc_all["date"] = ohlc_all["date"].astype(str).str.slice(0, 10)
    ohlc_all["symbol"] = ohlc_all["symbol"].astype(str).str.strip().str.upper()
    ohlc_all["close"] = pd.to_numeric(ohlc_all["close"], errors="coerce")
    ohlc_all = ohlc_all.dropna(subset=["date", "symbol", "close"]).drop_duplicates(["date", "symbol"], keep="last")

    idx_all = pd.concat([idx_tail, local_idx], ignore_index=True) if not local_idx.empty else idx_tail
    idx_lookup: Dict[str, float] = {}
    if not idx_all.empty:
        idx_all["date"] = idx_all["date"].astype(str).str.slice(0, 10)
        idx_all["idx_close"] = pd.to_numeric(idx_all["idx_close"], errors="coerce")
        for row in idx_all.dropna().drop_duplicates(["date"], keep="last").itertuples(index=False):
            idx_lookup[str(row.date)] = float(row.idx_close)

    broker_all = pd.concat([broker_tail, local_fs], ignore_index=True) if not local_fs.empty else broker_tail
    feat_df, _ = compute_features(ohlc_all, idx_all, broker_all, sector_map)

    feat_lookup: Dict[Tuple[str, str], Dict[str, float]] = {}
    for row in feat_df.itertuples(index=False):
        feat_lookup[(row.date, row.symbol)] = {
            "ret_5d": getattr(row, "ret_5d", np.nan),
            "volume": getattr(row, "volume", np.nan),
            "fs_buyer_seller_imbalance": getattr(row, "fs_buyer_seller_imbalance", np.nan),
        }

    trading_dates = sorted(ohlc_all["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    price_lookup = {
        (row.date, row.symbol): float(row.close)
        for row in ohlc_all.itertuples(index=False)
    }

    all_eval_rows: List[Dict] = []
    live_mistakes: Counter = Counter()
    val_mistakes: Counter = Counter()

    # 1. Live predictions saved in data/summary/*_ai_signals.csv
    summary_files = sorted((data_dir / "summary").glob("*_ai_signals.csv"))
    for f in summary_files:
        try:
            df = pd.read_csv(f)
            if df.empty:
                continue
            sec = df["sector"].astype(str).str.lower()
            is_bond = (
                sec.str.contains("debenture|mutual fund|preference", na=False)
                | df["symbol"].astype(str).str.contains(r"\d+$", regex=True)
            )
            picks = _select_model_picks(df[~is_bond].copy())
            graded, m_cnt = _grade_predictions_frame(
                picks, price_lookup, idx_lookup, feat_lookup, trading_dates, date_to_idx, tracking_mode="Live"
            )
            all_eval_rows.extend(graded)
            live_mistakes.update(m_cnt)
        except Exception as e:
            logger.debug(f"Error grading {f}: {e}")

    # 2. Recent 2026 out-of-sample picks (last ~10 resolved dates)
    bundle_path = models_dir / "nepse_models.joblib"
    if bundle_path.exists() and len(trading_dates) > 30:
        bundle = joblib.load(bundle_path)
        feat_scored, _ = compute_features(
            ohlc_all,
            idx_all,
            broker_all,
            sector_map,
            sector_encoder=bundle["sector_encoder"],
        )

        live_dates = {f.name[:10] for f in summary_files}
        eligible_dates = [
            d for d in trading_dates[:-HORIZON_DAYS]
            if d not in live_dates and d >= "2026-01-01"
        ][-10:]

        for d in eligible_dates:
            day_df = feat_scored[(feat_scored["date"] == d) & (feat_scored["volume"] > 0) & (feat_scored["close"] > 0)].copy()
            if day_df.empty:
                continue
            sec = day_df["sector"].astype(str).str.lower()
            is_bond = (
                sec.str.contains("debenture|mutual fund|preference", na=False)
                | day_df["symbol"].astype(str).str.contains(r"\d+$", regex=True)
            )
            day_df = day_df[~is_bond].copy()
            if day_df.empty:
                continue

            day_df["trend_up_prob"] = np.round(
                bundle["trend_model"].predict_proba(day_df[bundle["trend_features"]])[:, 1] * 100.0, 1
            )
            has_fs = day_df["fs_total_trades"].notna() & (day_df["fs_total_trades"] >= 3)
            day_df["broker_up_prob"] = np.nan
            if has_fs.any():
                day_df.loc[has_fs, "broker_up_prob"] = np.round(
                    bundle["broker_model"].predict_proba(day_df.loc[has_fs, bundle["broker_features"]])[:, 1] * 100.0, 1
                )
            day_df["behavior_group"] = day_df["symbol"].map(bundle.get("symbol_clusters", {})).fillna("New / Unclustered")
            day_df["master_up_prob"] = np.nan
            if "master_model" in bundle and has_fs.any():
                m_df = day_df.loc[has_fs].copy()
                m_df["m2_unusual_score"] = -bundle["anomaly_model"].decision_function(m_df[bundle["anomaly_features"]])
                m_df["m2_is_unusual"] = (bundle["anomaly_model"].predict(m_df[bundle["anomaly_features"]]) == -1).astype(int)
                m_df["m4_cluster_id"] = m_df["symbol"].map(bundle.get("symbol_cluster_id", {})).fillna(-1).astype(int)
                day_df.loc[has_fs, "master_up_prob"] = np.round(
                    bundle["master_model"].predict_proba(m_df[bundle["master_features"]])[:, 1] * 100.0, 1
                )
            day_df["combined_score"] = np.where(
                day_df["broker_up_prob"].notna() & day_df["master_up_prob"].notna(),
                np.round(0.65 * day_df["broker_up_prob"] + 0.35 * day_df["master_up_prob"], 1),
                np.where(day_df["broker_up_prob"].notna(), day_df["broker_up_prob"], day_df["trend_up_prob"]),
            )
            picks = _select_model_picks(day_df)
            graded, m_cnt = _grade_predictions_frame(
                picks, price_lookup, idx_lookup, feat_lookup, trading_dates, date_to_idx, tracking_mode="2026 Validation"
            )
            all_eval_rows.extend(graded)
            val_mistakes.update(m_cnt)

    out_df = pd.DataFrame(all_eval_rows)
    (data_dir / "latest").mkdir(parents=True, exist_ok=True)
    if not out_df.empty:
        out_df = out_df.sort_values(["pred_date", "combined_score"], ascending=[False, False])
    out_df.to_csv(data_dir / "latest" / "accuracy_log.csv", index=False)

    live_sub = out_df[out_df["tracking_mode"] == "Live"] if not out_df.empty else pd.DataFrame()
    val_sub = out_df[out_df["tracking_mode"] == "2026 Validation"] if not out_df.empty else pd.DataFrame()

    live_summary = _summarize_subset(live_sub, live_mistakes)
    live_summary["by_model"] = _summarize_by_model(live_sub)

    val_summary = _summarize_subset(val_sub, val_mistakes)
    val_summary["by_model"] = _summarize_by_model(val_sub)

    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "latest_market_date": trading_dates[-1] if trading_dates else None,
        "target_rule": "Correct if 5 trading days later close > +2.0% vs prediction day close",
        "live": live_summary,
        "recent_validation": val_summary,
    }
    (data_dir / "latest" / "accuracy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Updated accuracy_log.csv ({len(out_df)} picks) and accuracy_summary.json")
    return summary
