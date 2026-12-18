"""
Train all 4 base NEPSE AI models plus the Unified Master model
using strict time-based splits with zero future data leakage.

Models:
  1. trend_model:   5-day upward trend (>+2%) probability (HistGradientBoostingClassifier)
  2. anomaly_model: Unusual volume & price activity detector (IsolationForest)
  3. broker_model:  Broker accumulation -> 5-day upside probability (HistGradientBoostingClassifier)
  4. cluster_model: Stock behavior & volatility grouping (KMeans)
  5. master_model:  Unified model combining all price, volume, anomaly, broker, cluster, and market features
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import (
    ANOMALY_FEATURES,
    BROKER_FEATURES,
    TREND_FEATURES,
    build_training_dataset,
    load_local_repo_data,
    load_open_data_floorsheet,
    load_open_data_index,
    load_open_data_ohlc,
)

logger = logging.getLogger(__name__)

MASTER_FEATURES = list(
    dict.fromkeys(
        TREND_FEATURES
        + BROKER_FEATURES
        + ["abs_ret_1d", "m2_unusual_score", "m2_is_unusual", "m4_cluster_id"]
    )
)


def _eval_classifier(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    high_conf_mask = probs >= 0.60
    top_k = min(500, len(probs))
    top_idx = np.argsort(probs)[-top_k:]

    return {
        "test_rows": int(len(y_test)),
        "positive_rate": round(float(y_test.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4) if y_test.nunique() > 1 else None,
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "top_500_precision": round(float(y_test.iloc[top_idx].mean()), 4) if top_k > 0 else None,
        "high_conf_count": int(high_conf_mask.sum()),
        "high_conf_precision": (
            round(float(precision_score(y_test[high_conf_mask], np.ones(high_conf_mask.sum()), zero_division=0)), 4)
            if high_conf_mask.any()
            else None
        ),
    }


def _name_clusters(centers_df: pd.DataFrame) -> Dict[int, str]:
    """Assign human-readable names to K-Means clusters based on cluster center stats."""
    labels: Dict[int, str] = {}
    used = set()

    vol_rank = centers_df["volatility_20d"].rank(ascending=False)
    turn_rank = centers_df["log_turnover"].rank(ascending=False)
    ret_rank = centers_df["mean_ret_20d"].rank(ascending=False)

    for cid in centers_df.index:
        if turn_rank[cid] <= 1.5 and "High-Turnover Leaders" not in used:
            labels[cid] = "High-Turnover Leaders"
        elif vol_rank[cid] <= 1.5 and "High-Volatility Movers" not in used:
            labels[cid] = "High-Volatility Movers"
        elif ret_rank[cid] <= 1.5 and "Strong Momentum" not in used:
            labels[cid] = "Strong Momentum"
        elif turn_rank[cid] >= len(centers_df) - 0.5 and "Low-Liquidity / Thinly Traded" not in used:
            labels[cid] = "Low-Liquidity / Thinly Traded"
        elif vol_rank[cid] >= len(centers_df) - 1.5 and "Steady / Defensive" not in used:
            labels[cid] = "Steady / Defensive"
        else:
            labels[cid] = f"Mid-Cap Balanced #{cid + 1}"
        used.add(labels[cid])
    return labels


def train_all_models(
    open_data_dir: Path = Path(".tmp/nepse-open-data"),
    data_dir: Path = Path("data"),
    cache_dir: Path = Path(".tmp/cache"),
    models_dir: Path = Path("models"),
    split_date: str = "2026-01-01",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train Models 1-4 + Unified Master model and save compact artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    feat_df, sector_encoder = build_training_dataset(open_data_dir, data_dir, cache_dir)

    valid = feat_df[
        (feat_df["volume"] > 0)
        & (feat_df["close"] > 0)
        & feat_df["ret_20d"].notna()
    ].copy()
    sup = valid[valid["target_up_5d"].notna()].copy()

    # === Model 1: 5-Day Trend Predictor ===
    logger.info("Training Model 1: 5-Day Trend Predictor...")
    train_df = sup[sup["date"] < split_date]
    test_df = sup[sup["date"] >= split_date]

    trend_model = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=80,
        l2_regularization=1.0,
        random_state=42,
    )
    trend_model.fit(train_df[TREND_FEATURES], train_df["target_up_5d"].astype(int))
    trend_metrics = {
        "train_rows": int(len(train_df)),
        "train_date_range": f"{train_df['date'].min()} to {train_df['date'].max()}",
        "test_date_range": f"{test_df['date'].min()} to {test_df['date'].max()}" if not test_df.empty else "N/A",
        **_eval_classifier(trend_model, test_df[TREND_FEATURES], test_df["target_up_5d"].astype(int)),
    }
    logger.info(f"Model 1 Metrics: {trend_metrics}")

    # === Model 2: Unusual Activity / Anomaly Detector ===
    logger.info("Training Model 2: Unusual Activity Detector...")
    anom_train = valid[(valid["date"] < split_date) & valid["vol_ratio_20d"].notna()].copy()
    anomaly_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(n_estimators=150, contamination=0.03, random_state=42, n_jobs=-1)),
    ])
    anomaly_model.fit(anom_train[ANOMALY_FEATURES])

    anom_test = valid[(valid["date"] >= split_date) & valid["vol_ratio_20d"].notna()].copy()
    if not anom_test.empty:
        anom_flags = anomaly_model.predict(anom_test[ANOMALY_FEATURES]) == -1
        anom_metrics = {
            "train_rows": int(len(anom_train)),
            "test_rows": int(len(anom_test)),
            "flagged_rate": round(float(anom_flags.mean()), 4),
            "avg_vol_ratio_flagged": round(float(anom_test.loc[anom_flags, "vol_ratio_20d"].mean()), 2)
            if anom_flags.any()
            else None,
            "avg_vol_ratio_normal": round(float(anom_test.loc[~anom_flags, "vol_ratio_20d"].mean()), 2),
        }
    else:
        anom_metrics = {"train_rows": int(len(anom_train)), "test_rows": 0}
    logger.info(f"Model 2 Metrics: {anom_metrics}")

    # === Model 3: Broker Flow Predictor ===
    logger.info("Training Model 3: Broker Flow Predictor...")
    broker_sup = sup[sup["fs_total_trades"].notna() & (sup["fs_total_trades"] >= 5)].copy()
    b_train = broker_sup[broker_sup["date"] < split_date]
    b_test = broker_sup[broker_sup["date"] >= split_date]

    broker_model = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=42,
    )
    broker_model.fit(b_train[BROKER_FEATURES], b_train["target_up_5d"].astype(int))
    broker_metrics = {
        "train_rows": int(len(b_train)),
        "train_date_range": f"{b_train['date'].min()} to {b_train['date'].max()}",
        "test_date_range": f"{b_test['date'].min()} to {b_test['date'].max()}" if not b_test.empty else "N/A",
        **_eval_classifier(broker_model, b_test[BROKER_FEATURES], b_test["target_up_5d"].astype(int)),
    }
    logger.info(f"Model 3 Metrics: {broker_metrics}")

    # === Model 4: Stock Behavior & Risk Clustering ===
    logger.info("Training Model 4: Stock Behavior Clustering...")
    max_date = valid["date"].max()
    recent_dates = sorted(valid["date"].unique())[-250:]
    recent = valid[valid["date"].isin(recent_dates)].copy()
    recent["turnover_est"] = recent["close"] * recent["volume"]

    sym_stats = (
        recent.groupby("symbol", as_index=False)
        .agg(
            days=("date", "count"),
            mean_ret_20d=("ret_20d", "mean"),
            volatility_20d=("volatility_20d", "mean"),
            avg_intraday_range=("intraday_range", "mean"),
            avg_turnover=("turnover_est", "mean"),
        )
    )
    sym_stats = sym_stats[(sym_stats["days"] >= 30) & sym_stats["volatility_20d"].notna()].copy()
    sym_stats["log_turnover"] = np.log1p(sym_stats["avg_turnover"].clip(lower=0.0))

    cluster_cols = ["mean_ret_20d", "volatility_20d", "avg_intraday_range", "log_turnover"]
    cluster_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=6, random_state=42, n_init=10)),
    ])
    sym_stats["cluster_id"] = cluster_pipe.fit_predict(sym_stats[cluster_cols])

    centers_df = sym_stats.groupby("cluster_id")[cluster_cols].mean()
    cluster_labels = _name_clusters(centers_df)
    sym_stats["cluster_name"] = sym_stats["cluster_id"].map(cluster_labels)
    symbol_clusters = dict(zip(sym_stats["symbol"], sym_stats["cluster_name"]))
    symbol_cluster_id = dict(zip(sym_stats["symbol"], sym_stats["cluster_id"].astype(int)))
    cluster_metrics = {
        "symbols_clustered": int(len(sym_stats)),
        "cluster_counts": sym_stats["cluster_name"].value_counts().to_dict(),
    }
    logger.info(f"Model 4 Metrics: {cluster_metrics}")

    # === Model 5: Unified Master Model (all 4 feature domains combined) ===
    logger.info("Training Master Model (all 4 feature domains combined)...")
    m_sup = broker_sup.copy()
    m_sup["m2_unusual_score"] = -anomaly_model.decision_function(m_sup[ANOMALY_FEATURES])
    m_sup["m2_is_unusual"] = (anomaly_model.predict(m_sup[ANOMALY_FEATURES]) == -1).astype(int)
    m_sup["m4_cluster_id"] = m_sup["symbol"].map(symbol_cluster_id).fillna(-1).astype(int)

    m_train = m_sup[m_sup["date"] < split_date]
    m_test = m_sup[m_sup["date"] >= split_date]

    master_model = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=42,
    )
    master_model.fit(m_train[MASTER_FEATURES], m_train["target_up_5d"].astype(int))
    master_metrics = {
        "train_rows": int(len(m_train)),
        "train_date_range": f"{m_train['date'].min()} to {m_train['date'].max()}",
        "test_date_range": f"{m_test['date'].min()} to {m_test['date'].max()}" if not m_test.empty else "N/A",
        **_eval_classifier(master_model, m_test[MASTER_FEATURES], m_test["target_up_5d"].astype(int)),
    }
    logger.info(f"Master Model Metrics: {master_metrics}")

    # Save compact model bundle
    bundle = {
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "split_date": split_date,
        "latest_training_date": str(max_date),
        "trend_model": trend_model,
        "anomaly_model": anomaly_model,
        "broker_model": broker_model,
        "cluster_model": cluster_pipe,
        "master_model": master_model,
        "cluster_labels": cluster_labels,
        "symbol_clusters": symbol_clusters,
        "symbol_cluster_id": symbol_cluster_id,
        "sector_encoder": sector_encoder,
        "trend_features": TREND_FEATURES,
        "anomaly_features": ANOMALY_FEATURES,
        "broker_features": BROKER_FEATURES,
        "master_features": MASTER_FEATURES,
    }
    model_path = models_dir / "nepse_models.joblib"
    joblib.dump(bundle, model_path, compress=3)
    logger.info(f"Saved model bundle to {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")

    # Save compact rolling tails
    ohlc_hist = load_open_data_ohlc(open_data_dir, cache_dir)
    idx_hist = load_open_data_index(open_data_dir, cache_dir)
    broker_hist = load_open_data_floorsheet(open_data_dir, cache_dir)
    local_ohlc, local_idx, local_fs, _ = load_local_repo_data(data_dir)

    ohlc_all = pd.concat([ohlc_hist, local_ohlc], ignore_index=True) if not local_ohlc.empty else ohlc_hist
    tail_dates = sorted(ohlc_all["date"].astype(str).unique())[-75:]
    ohlc_tail = ohlc_all[ohlc_all["date"].astype(str).isin(tail_dates)].drop_duplicates(["date", "symbol"], keep="last")
    ohlc_tail.to_csv(models_dir / "history_tail.csv.gz", index=False, compression="gzip")

    idx_all = pd.concat([idx_hist, local_idx], ignore_index=True) if not local_idx.empty else idx_hist
    idx_tail = idx_all[idx_all["date"].astype(str).isin(tail_dates)].drop_duplicates(["date"], keep="last")
    idx_tail.to_csv(models_dir / "index_tail.csv.gz", index=False, compression="gzip")

    broker_all = pd.concat([broker_hist, local_fs], ignore_index=True) if not local_fs.empty else broker_hist
    fs_tail_dates = sorted(broker_all["date"].astype(str).unique())[-20:]
    broker_tail = broker_all[broker_all["date"].astype(str).isin(fs_tail_dates)].drop_duplicates(["date", "symbol"], keep="last")
    broker_tail.to_csv(models_dir / "broker_tail.csv.gz", index=False, compression="gzip")

    all_metrics = {
        "trained_at": bundle["trained_at"],
        "split_date": split_date,
        "latest_data_date": str(max_date),
        "trend_model": trend_metrics,
        "anomaly_model": anom_metrics,
        "broker_model": broker_metrics,
        "cluster_model": cluster_metrics,
        "master_model": master_metrics,
    }
    (models_dir / "training_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    return bundle, all_metrics
