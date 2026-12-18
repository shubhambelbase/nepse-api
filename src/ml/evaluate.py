"""
Evaluate past AI predictions against actual prices 5 trading days later.

Automatically grades saved daily predictions in data/summary/*_ai_signals.csv
as Correct, Wrong, or Pending, and also records recent unseen 2026 validation picks.
Outputs:
  - data/latest/accuracy_log.csv
  - data/latest/accuracy_summary.json
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .features import compute_features, load_local_repo_data

logger = logging.getLogger(__name__)

TARGET_RETURN = 0.02  # +2.0% over 5 trading days
HORIZON_DAYS = 5
TOP_N_PER_DAY = 15


def _grade_predictions_frame(
    preds_df: pd.DataFrame,
    price_lookup: Dict[tuple, float],
    trading_dates: List[str],
    date_to_idx: Dict[str, int],
    tracking_mode: str,
) -> List[Dict]:
    """Compare a prediction DataFrame against actual closes 5 trading days later."""
    rows: List[Dict] = []
    if preds_df.empty:
        return rows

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
        else:
            eval_date = latest_known_date
            close_later = price_lookup.get((latest_known_date, sym)) if latest_known_date else None
            days_elapsed = (len(trading_dates) - 1) - d_idx

        actual_ret_pct: Optional[float] = None
        if close_later is not None and close_later > 0:
            actual_ret_pct = round(((close_later - float(close_then)) / float(close_then)) * 100.0, 2)

        if target_idx < len(trading_dates) and actual_ret_pct is not None:
            status = "Correct" if (actual_ret_pct / 100.0) > TARGET_RETURN else "Wrong"
        elif target_idx < len(trading_dates) and actual_ret_pct is None:
            status = "No Data"
        else:
            status = "Pending"

        rows.append({
            "tracking_mode": tracking_mode,
            "pred_date": pred_date,
            "eval_date": eval_date or "",
            "days_elapsed": int(days_elapsed),
            "symbol": sym,
            "sector": str(r.get("sector", "Unknown")),
            "price_then": round(float(close_then), 2),
            "price_later": round(float(close_later), 2) if close_later is not None else None,
            "actual_return_pct": actual_ret_pct,
            "trend_up_prob": round(float(r["trend_up_prob"]), 1) if pd.notna(r.get("trend_up_prob")) else None,
            "broker_up_prob": round(float(r["broker_up_prob"]), 1) if pd.notna(r.get("broker_up_prob")) else None,
            "combined_score": round(float(r["combined_score"]), 1) if pd.notna(r.get("combined_score")) else None,
            "behavior_group": str(r.get("behavior_group", "")),
            "status": status,
        })
    return rows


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

    trading_dates = sorted(ohlc_all["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(trading_dates)}
    price_lookup = {
        (row.date, row.symbol): float(row.close)
        for row in ohlc_all.itertuples(index=False)
    }

    all_eval_rows: List[Dict] = []

    # 1. Live predictions saved in data/summary/*_ai_signals.csv
    summary_files = sorted((data_dir / "summary").glob("*_ai_signals.csv"))
    for f in summary_files:
        try:
            df = pd.read_csv(f)
            if df.empty:
                continue
            # Track the top N highest-scored equity picks per day (avoid bonds/debentures clutter)
            sec = df["sector"].astype(str).str.lower()
            is_bond = (
                sec.str.contains("debenture|mutual fund|preference", na=False)
                | df["symbol"].astype(str).str.contains(r"\d{2,4}$", regex=True)
            )
            picks = df[~is_bond].sort_values("combined_score", ascending=False).head(TOP_N_PER_DAY)
            all_eval_rows.extend(
                _grade_predictions_frame(picks, price_lookup, trading_dates, date_to_idx, tracking_mode="Live")
            )
        except Exception as e:
            logger.debug(f"Error grading {f}: {e}")

    # 2. Recent 2026 out-of-sample picks (last ~12 resolved dates from history_tail + broker_tail)
    bundle_path = models_dir / "nepse_models.joblib"
    if bundle_path.exists() and len(trading_dates) > 30:
        bundle = joblib.load(bundle_path)
        idx_all = pd.concat([idx_tail, local_idx], ignore_index=True) if not local_idx.empty else idx_tail
        broker_all = pd.concat([broker_tail, local_fs], ignore_index=True) if not local_fs.empty else broker_tail
        feat_df, _ = compute_features(
            ohlc_all,
            idx_all,
            broker_all,
            sector_map,
            sector_encoder=bundle["sector_encoder"],
        )

        # Pick resolved dates where 5 trading days have already elapsed and broker data exists
        live_dates = {f.name[:10] for f in summary_files}
        eligible_dates = [
            d for d in trading_dates[:-HORIZON_DAYS]
            if d not in live_dates and d >= "2026-01-01"
        ][-10:]

        for d in eligible_dates:
            day_df = feat_df[(feat_df["date"] == d) & (feat_df["volume"] > 0) & (feat_df["close"] > 0)].copy()
            if day_df.empty:
                continue
            sec = day_df["sector"].astype(str).str.lower()
            is_bond = (
                sec.str.contains("debenture|mutual fund|preference", na=False)
                | day_df["symbol"].astype(str).str.contains(r"\d{2,4}$", regex=True)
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
            day_df["combined_score"] = np.where(
                day_df["broker_up_prob"].notna(),
                np.round(0.6 * day_df["trend_up_prob"] + 0.4 * day_df["broker_up_prob"], 1),
                day_df["trend_up_prob"],
            )
            day_df["behavior_group"] = day_df["symbol"].map(bundle.get("symbol_clusters", {})).fillna("New / Unclustered")
            picks = day_df.sort_values("combined_score", ascending=False).head(10)
            all_eval_rows.extend(
                _grade_predictions_frame(picks, price_lookup, trading_dates, date_to_idx, tracking_mode="2026 Validation")
            )

    out_df = pd.DataFrame(all_eval_rows)
    (data_dir / "latest").mkdir(parents=True, exist_ok=True)
    if not out_df.empty:
        out_df = out_df.sort_values(["pred_date", "combined_score"], ascending=[False, False])
    out_df.to_csv(data_dir / "latest" / "accuracy_log.csv", index=False)

    def _summarize(sub: pd.DataFrame) -> Dict:
        if sub.empty:
            return {"total": 0, "resolved": 0, "pending": 0, "correct": 0, "wrong": 0, "win_rate_pct": None, "avg_return_pct": None}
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
        }

    live_sub = out_df[out_df["tracking_mode"] == "Live"] if not out_df.empty else pd.DataFrame()
    val_sub = out_df[out_df["tracking_mode"] == "2026 Validation"] if not out_df.empty else pd.DataFrame()

    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "latest_market_date": trading_dates[-1] if trading_dates else None,
        "target_rule": "Correct if 5 trading days later close > +2.0% vs prediction day close",
        "live": _summarize(live_sub),
        "recent_validation": _summarize(val_sub),
    }
    (data_dir / "latest" / "accuracy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(f"Updated accuracy_log.csv ({len(out_df)} picks) and accuracy_summary.json")
    return summary
