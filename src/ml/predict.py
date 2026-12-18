"""
Generate daily AI market signals from saved models and latest NEPSE CSVs.

Outputs:
  - data/latest/ai_signals.csv
  - data/latest/ai_signals.md
  - data/summary/YYYY-MM-DD_ai_signals.csv
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .features import compute_features, load_local_repo_data

logger = logging.getLogger(__name__)


def _describe_anomaly(row: pd.Series) -> str:
    reasons: List[str] = []
    if pd.notna(row.get("vol_ratio_20d")) and row["vol_ratio_20d"] >= 2.5:
        reasons.append(f"Volume {row['vol_ratio_20d']:.1f}x avg")
    if pd.notna(row.get("ret_1d")) and abs(row["ret_1d"]) >= 0.04:
        direction = "surge" if row["ret_1d"] > 0 else "drop"
        reasons.append(f"Price {direction} {row['ret_1d'] * 100:+.1f}%")
    if pd.notna(row.get("intraday_range")) and row["intraday_range"] >= 0.06:
        reasons.append(f"Wide swing {row['intraday_range'] * 100:.1f}%")
    if not reasons:
        reasons.append("Unusual volume/price pattern")
    return ", ".join(reasons)


def generate_daily_signals(
    models_dir: Path = Path("models"),
    data_dir: Path = Path("data"),
    target_date: Optional[str] = None,
) -> pd.DataFrame:
    """Load compact models + rolling tails + latest data/ CSVs and score stocks."""
    bundle_path = models_dir / "nepse_models.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Trained model bundle not found at {bundle_path}. Run scripts/train_models.py first.")

    bundle = joblib.load(bundle_path)

    # Load rolling historical tails saved at training time
    ohlc_tail = pd.read_csv(models_dir / "history_tail.csv.gz") if (models_dir / "history_tail.csv.gz").exists() else pd.DataFrame()
    idx_tail = pd.read_csv(models_dir / "index_tail.csv.gz") if (models_dir / "index_tail.csv.gz").exists() else pd.DataFrame()
    broker_tail = pd.read_csv(models_dir / "broker_tail.csv.gz") if (models_dir / "broker_tail.csv.gz").exists() else pd.DataFrame()

    # Load new daily snapshots from data/
    local_ohlc, local_idx, local_fs, sector_map = load_local_repo_data(data_dir)

    ohlc_all = pd.concat([ohlc_tail, local_ohlc], ignore_index=True) if not local_ohlc.empty else ohlc_tail
    idx_all = pd.concat([idx_tail, local_idx], ignore_index=True) if not local_idx.empty else idx_tail
    broker_all = pd.concat([broker_tail, local_fs], ignore_index=True) if not local_fs.empty else broker_tail

    feat_df, _ = compute_features(
        ohlc_all,
        idx_all,
        broker_all,
        sector_map,
        sector_encoder=bundle["sector_encoder"],
    )

    latest_date = target_date or str(feat_df["date"].max())
    day_df = feat_df[(feat_df["date"] == latest_date) & (feat_df["volume"] > 0) & (feat_df["close"] > 0)].copy()
    if day_df.empty:
        raise RuntimeError(f"No traded stock rows found for date {latest_date}.")

    # Model 1: Trend probability
    trend_probs = bundle["trend_model"].predict_proba(day_df[bundle["trend_features"]])[:, 1]
    day_df["trend_up_prob"] = np.round(trend_probs * 100.0, 1)

    # Model 2: Anomaly / unusual activity
    anom_preds = bundle["anomaly_model"].predict(day_df[bundle["anomaly_features"]])
    anom_scores = -bundle["anomaly_model"].decision_function(day_df[bundle["anomaly_features"]])
    day_df["unusual_score"] = np.round(anom_scores, 3)
    day_df["is_unusual"] = anom_preds == -1
    day_df["unusual_reason"] = np.where(
        day_df["is_unusual"],
        day_df.apply(_describe_anomaly, axis=1),
        "",
    )

    # Model 3: Broker flow probability (only where floorsheet rows exist for that symbol)
    has_fs = day_df["fs_total_trades"].notna() & (day_df["fs_total_trades"] >= 3)
    day_df["broker_up_prob"] = np.nan
    if has_fs.any():
        b_probs = bundle["broker_model"].predict_proba(day_df.loc[has_fs, bundle["broker_features"]])[:, 1]
        day_df.loc[has_fs, "broker_up_prob"] = np.round(b_probs * 100.0, 1)

    # Model 4: Behavior cluster
    symbol_clusters: Dict[str, str] = bundle.get("symbol_clusters", {})
    symbol_cluster_id: Dict[str, int] = bundle.get("symbol_cluster_id", {})
    day_df["behavior_group"] = day_df["symbol"].map(symbol_clusters).fillna("New / Unclustered")

    # Model 5: Unified Master model (all 4 feature domains combined)
    day_df["master_up_prob"] = np.nan
    if "master_model" in bundle and has_fs.any():
        m_df = day_df.loc[has_fs].copy()
        m_df["m2_unusual_score"] = m_df["unusual_score"]
        m_df["m2_is_unusual"] = m_df["is_unusual"].astype(int)
        m_df["m4_cluster_id"] = m_df["symbol"].map(symbol_cluster_id).fillna(-1).astype(int)
        m_probs = bundle["master_model"].predict_proba(m_df[bundle["master_features"]])[:, 1]
        day_df.loc[has_fs, "master_up_prob"] = np.round(m_probs * 100.0, 1)

    # Combined score blends Broker Prob (65%) + Master Prob (35%) when broker data exists
    day_df["combined_score"] = np.where(
        day_df["broker_up_prob"].notna() & day_df["master_up_prob"].notna(),
        np.round(0.65 * day_df["broker_up_prob"] + 0.35 * day_df["master_up_prob"], 1),
        np.where(day_df["broker_up_prob"].notna(), day_df["broker_up_prob"], day_df["trend_up_prob"]),
    )

    out_cols = [
        "date",
        "symbol",
        "sector",
        "close",
        "ret_1d",
        "ret_5d",
        "volume",
        "vol_ratio_20d",
        "trend_up_prob",
        "broker_up_prob",
        "master_up_prob",
        "combined_score",
        "fs_buyer_seller_imbalance",
        "is_unusual",
        "unusual_score",
        "unusual_reason",
        "behavior_group",
    ]
    out_df = day_df[out_cols].copy()
    out_df["ret_1d_pct"] = np.round(out_df["ret_1d"] * 100.0, 2)
    out_df["ret_5d_pct"] = np.round(out_df["ret_5d"] * 100.0, 2)
    out_df["vol_ratio_20d"] = np.round(out_df["vol_ratio_20d"], 2)
    out_df["fs_buyer_seller_imbalance"] = np.round(out_df["fs_buyer_seller_imbalance"], 3)
    out_df = out_df.drop(columns=["ret_1d", "ret_5d"]).sort_values("combined_score", ascending=False)

    # Save CSV outputs
    (data_dir / "latest").mkdir(parents=True, exist_ok=True)
    (data_dir / "summary").mkdir(parents=True, exist_ok=True)
    out_df.to_csv(data_dir / "latest" / "ai_signals.csv", index=False)
    out_df.to_csv(data_dir / "summary" / f"{latest_date}_ai_signals.csv", index=False)

    # Copy training metrics into data/latest/ so GitHub Pages dashboard can display model performance
    metrics_src = models_dir / "training_metrics.json"
    if metrics_src.exists():
        (data_dir / "latest" / "training_metrics.json").write_text(
            metrics_src.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    # Build human-readable Markdown report
    md = _build_signals_markdown(latest_date, out_df, bundle.get("trained_at", ""))
    (data_dir / "latest" / "ai_signals.md").write_text(md, encoding="utf-8")
    (data_dir / "summary" / f"{latest_date}_ai_signals.md").write_text(md, encoding="utf-8")

    logger.info(f"Generated AI signals for {latest_date} ({len(out_df)} stocks)")
    return out_df


def _fmt_pct(val: float) -> str:
    return f"{val:+.2f}%" if pd.notna(val) else "N/A"


def _build_signals_markdown(report_date: str, df: pd.DataFrame, trained_at: str) -> str:
    lines = [
        f"# NEPSE AI Market Signals ({report_date})",
        "",
        f"Educational research signals across {len(df)} traded stocks. Not financial advice.",
        "",
        "## Top Upward Trend Candidates (Master + Model 3)",
        "",
        "| Symbol | Sector | Close | 1D % | Trend Prob | Broker Prob | Master Prob | Group |",
        "|--------|--------|------:|-----:|-----------:|------------:|------------:|-------|",
    ]
    for _, r in df.head(15).iterrows():
        b_str = f"{r['broker_up_prob']:.1f}%" if pd.notna(r["broker_up_prob"]) else "N/A"
        m_str = f"{r['master_up_prob']:.1f}%" if pd.notna(r.get("master_up_prob")) else "N/A"
        lines.append(
            f"| {r['symbol']} | {r['sector']} | {r['close']:.2f} | "
            f"{_fmt_pct(r['ret_1d_pct'])} | {r['trend_up_prob']:.1f}% | {b_str} | {m_str} | {r['behavior_group']} |"
        )

    unusual = df[df["is_unusual"]].sort_values("unusual_score", ascending=False).head(15)
    lines.extend([
        "",
        "## Unusual Volume and Activity Alerts (Model 2)",
        "",
    ])
    if unusual.empty:
        lines.append("No stocks flagged with unusual activity today.")
    else:
        lines.extend([
            "| Symbol | Sector | Close | 1D % | Vol vs 20D Avg | Reason |",
            "|--------|--------|------:|-----:|---------------:|--------|",
        ])
        for _, r in unusual.iterrows():
            vr = f"{r['vol_ratio_20d']:.2f}x" if pd.notna(r["vol_ratio_20d"]) else "N/A"
            lines.append(
                f"| {r['symbol']} | {r['sector']} | {r['close']:.2f} | "
                f"{_fmt_pct(r['ret_1d_pct'])} | {vr} | {r['unusual_reason']} |"
            )

    broker_top = (
        df[df["broker_up_prob"].notna()]
        .sort_values(["broker_up_prob", "fs_buyer_seller_imbalance"], ascending=False)
        .head(12)
    )
    lines.extend([
        "",
        "## Broker Accumulation Signals (Model 3)",
        "",
    ])
    if broker_top.empty:
        lines.append("No sufficient floor sheet data for broker signals today.")
    else:
        lines.extend([
            "| Symbol | Sector | Close | Buyer-Seller Imbalance | Broker Up Prob |",
            "|--------|--------|------:|-----------------------:|---------------:|",
        ])
        for _, r in broker_top.iterrows():
            imb = f"{r['fs_buyer_seller_imbalance']:+.3f}" if pd.notna(r["fs_buyer_seller_imbalance"]) else "N/A"
            lines.append(
                f"| {r['symbol']} | {r['sector']} | {r['close']:.2f} | {imb} | {r['broker_up_prob']:.1f}% |"
            )

    grp_counts = df["behavior_group"].value_counts()
    lines.extend([
        "",
        "## Behavior Group Breakdown (Model 4)",
        "",
        "| Behavior Group | Traded Stocks Today |",
        "|----------------|--------------------:|",
    ])
    for grp, cnt in grp_counts.items():
        lines.append(f"| {grp} | {int(cnt)} |")

    lines.extend(["", f"Models trained: `{trained_at}`", ""])
    return "\n".join(lines)
