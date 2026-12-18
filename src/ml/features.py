"""
Feature engineering for NEPSE AI models.

Loads historical data from .tmp/nepse-open-data (when training locally)
and merges daily snapshots from data/ (live prices, indices, floorsheet, companies).
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TREND_FEATURES = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "dist_sma5",
    "dist_sma20",
    "dist_sma50",
    "sma5_vs_sma20",
    "volatility_5d",
    "volatility_20d",
    "intraday_range",
    "close_position",
    "gap_1d",
    "vol_ratio_5d",
    "vol_ratio_20d",
    "rsi_14",
    "idx_ret_1d",
    "idx_ret_5d",
    "idx_dist_sma20",
    "breadth_adv_ratio",
    "sector_code",
]

ANOMALY_FEATURES = [
    "vol_ratio_20d",
    "vol_ratio_5d",
    "intraday_range",
    "abs_ret_1d",
    "gap_1d",
    "close_position",
]

BROKER_FEATURES = [
    "fs_total_trades",
    "fs_avg_trade_amount",
    "fs_unique_buyers",
    "fs_unique_sellers",
    "fs_top3_buyer_share",
    "fs_top3_seller_share",
    "fs_buyer_seller_imbalance",
    "fs_top_buyer_net_ratio",
    "fs_imbalance_3d",
    "fs_imbalance_5d",
    "fs_top3_buyer_5d",
    "ret_1d",
    "ret_5d",
    "vol_ratio_20d",
    "idx_ret_1d",
]


def aggregate_floorsheet_df(df: pd.DataFrame, default_date: Optional[str] = None) -> pd.DataFrame:
    """
    Aggregate raw trade-by-trade floorsheet rows into per-(date, symbol) broker metrics.
    Works for both nepse-open-data schema and nepse-api floorsheet CSV schema.
    """
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    # Normalize column names across both schemas (prefer numeric broker IDs when available)
    col_map = {}
    if "stockSymbol" in work.columns and "symbol" not in work.columns:
        col_map["stockSymbol"] = "symbol"

    if "buyer" not in work.columns:
        if "buyer_broker_id" in work.columns and work["buyer_broker_id"].notna().any():
            work["buyer"] = work["buyer_broker_id"].fillna(work.get("buyer_broker", ""))
        elif "buyerMemberId" in work.columns:
            col_map["buyerMemberId"] = "buyer"
        elif "buyer_broker" in work.columns:
            col_map["buyer_broker"] = "buyer"

    if "seller" not in work.columns:
        if "seller_broker_id" in work.columns and work["seller_broker_id"].notna().any():
            work["seller"] = work["seller_broker_id"].fillna(work.get("seller_broker", ""))
        elif "sellerMemberId" in work.columns:
            col_map["sellerMemberId"] = "seller"
        elif "seller_broker" in work.columns:
            col_map["seller_broker"] = "seller"

    if "trade_date" in work.columns and "date" not in work.columns:
        col_map["trade_date"] = "date"
    work = work.rename(columns=col_map)

    if "symbol" not in work.columns or "buyer" not in work.columns or "seller" not in work.columns:
        return pd.DataFrame()

    if "date" not in work.columns or work["date"].isna().all():
        work["date"] = default_date
    work["date"] = work["date"].astype(str).str.slice(0, 10)
    work["symbol"] = work["symbol"].astype(str).str.strip().str.upper()
    work["buyer"] = work["buyer"].astype(str).str.strip()
    work["seller"] = work["seller"].astype(str).str.strip()
    work["quantity"] = pd.to_numeric(work["quantity"], errors="coerce").fillna(0.0)
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)
    work = work[work["symbol"].ne("") & work["quantity"].gt(0)]
    if work.empty:
        return pd.DataFrame()

    # Basic per-(date, symbol) totals
    base = (
        work.groupby(["date", "symbol"], as_index=False)
        .agg(
            fs_total_trades=("quantity", "count"),
            fs_total_qty=("quantity", "sum"),
            fs_total_amount=("amount", "sum"),
            fs_unique_buyers=("buyer", "nunique"),
            fs_unique_sellers=("seller", "nunique"),
        )
    )
    base["fs_avg_trade_amount"] = np.where(
        base["fs_total_trades"] > 0,
        base["fs_total_amount"] / base["fs_total_trades"],
        0.0,
    )

    # Buyer concentration (top 3 buyers & #1 buyer)
    buyer_grp = (
        work.groupby(["date", "symbol", "buyer"], as_index=False)["quantity"]
        .sum()
        .sort_values(["date", "symbol", "quantity"], ascending=[True, True, False])
    )
    buyer_grp["rank"] = buyer_grp.groupby(["date", "symbol"]).cumcount() + 1
    top3_buy = (
        buyer_grp[buyer_grp["rank"] <= 3]
        .groupby(["date", "symbol"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "top3_buy_qty"})
    )
    top1_buyer = (
        buyer_grp[buyer_grp["rank"] == 1][["date", "symbol", "buyer", "quantity"]]
        .rename(columns={"buyer": "top_buyer", "quantity": "top_buyer_buy_qty"})
    )

    # Seller concentration (top 3 sellers) and #1 buyer's sold qty
    seller_grp = (
        work.groupby(["date", "symbol", "seller"], as_index=False)["quantity"]
        .sum()
        .sort_values(["date", "symbol", "quantity"], ascending=[True, True, False])
    )
    seller_grp["rank"] = seller_grp.groupby(["date", "symbol"]).cumcount() + 1
    top3_sell = (
        seller_grp[seller_grp["rank"] <= 3]
        .groupby(["date", "symbol"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "top3_sell_qty"})
    )

    top1_sold = (
        top1_buyer.merge(
            seller_grp[["date", "symbol", "seller", "quantity"]],
            left_on=["date", "symbol", "top_buyer"],
            right_on=["date", "symbol", "seller"],
            how="left",
        )[["date", "symbol", "top_buyer_buy_qty", "quantity"]]
        .rename(columns={"quantity": "top_buyer_sell_qty"})
    )
    top1_sold["top_buyer_sell_qty"] = top1_sold["top_buyer_sell_qty"].fillna(0.0)

    out = base.merge(top3_buy, on=["date", "symbol"], how="left")
    out = out.merge(top3_sell, on=["date", "symbol"], how="left")
    out = out.merge(top1_sold, on=["date", "symbol"], how="left")

    out["fs_top3_buyer_share"] = out["top3_buy_qty"].fillna(0.0) / out["fs_total_qty"]
    out["fs_top3_seller_share"] = out["top3_sell_qty"].fillna(0.0) / out["fs_total_qty"]
    out["fs_buyer_seller_imbalance"] = out["fs_top3_buyer_share"] - out["fs_top3_seller_share"]
    out["fs_top_buyer_net_ratio"] = (
        (out["top_buyer_buy_qty"].fillna(0.0) - out["top_buyer_sell_qty"].fillna(0.0))
        / out["fs_total_qty"]
    )

    keep_cols = [
        "date",
        "symbol",
        "fs_total_trades",
        "fs_total_qty",
        "fs_total_amount",
        "fs_avg_trade_amount",
        "fs_unique_buyers",
        "fs_unique_sellers",
        "fs_top3_buyer_share",
        "fs_top3_seller_share",
        "fs_buyer_seller_imbalance",
        "fs_top_buyer_net_ratio",
    ]
    return out[keep_cols]


def load_open_data_ohlc(open_data_dir: Path, cache_dir: Path) -> pd.DataFrame:
    """Load and cache adjusted OHLCV stock data from nepse-open-data."""
    cache_file = cache_dir / "ohlc_adjusted.csv.gz"
    if cache_file.exists():
        logger.info(f"Loading cached OHLC data from {cache_file}")
        return pd.read_csv(cache_file)

    stock_dir = open_data_dir / "ohlc_adjusted_stock"
    files = sorted(stock_dir.glob("adj_*.csv"))
    logger.info(f"Reading {len(files)} historical OHLC files from {stock_dir}...")
    frames: List[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_csv(f, usecols=["date", "open", "high", "low", "close", "volume", "symbol"])
            if not df.empty:
                frames.append(df)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "symbol"])

    merged = pd.concat(frames, ignore_index=True)
    merged["date"] = merged["date"].astype(str).str.slice(0, 10)
    merged["symbol"] = merged["symbol"].astype(str).str.strip().str.upper()
    for col in ["open", "high", "low", "close", "volume"]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged = merged.dropna(subset=["date", "symbol", "close"])
    merged = merged.drop_duplicates(subset=["date", "symbol"], keep="last").sort_values(["symbol", "date"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(cache_file, index=False, compression="gzip")
    logger.info(f"Cached {len(merged)} historical OHLC rows to {cache_file}")
    return merged


def load_open_data_index(open_data_dir: Path, cache_dir: Path) -> pd.DataFrame:
    """Load and cache NEPSE benchmark index history from nepse-open-data."""
    cache_file = cache_dir / "nepse_index_hist.csv.gz"
    if cache_file.exists():
        logger.info(f"Loading cached index data from {cache_file}")
        return pd.read_csv(cache_file)

    idx_dir = open_data_dir / "ohlc_index"
    files = sorted(idx_dir.glob("adj_*.csv"))
    logger.info(f"Reading {len(files)} historical index files from {idx_dir}...")
    frames: List[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_csv(f, usecols=["date", "close", "symbol"])
            if df.empty:
                continue
            syms = df["symbol"].astype(str)
            nepse_rows = df[syms.str.upper().isin(["NEPSE", "NEPSE_INDEX", "NEPSE INDEX"])]
            if not nepse_rows.empty:
                frames.append(nepse_rows.iloc[[0]][["date", "close"]].rename(columns={"close": "idx_close"}))
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(columns=["date", "idx_close"])

    merged = pd.concat(frames, ignore_index=True)
    merged["date"] = merged["date"].astype(str).str.slice(0, 10)
    merged["idx_close"] = pd.to_numeric(merged["idx_close"], errors="coerce")
    merged = merged.dropna().drop_duplicates(subset=["date"], keep="last").sort_values("date")

    cache_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(cache_file, index=False, compression="gzip")
    logger.info(f"Cached {len(merged)} index rows to {cache_file}")
    return merged


def load_open_data_floorsheet(open_data_dir: Path, cache_dir: Path) -> pd.DataFrame:
    """Aggregate and cache daily broker features from nepse-open-data floorsheets."""
    cache_file = cache_dir / "broker_daily.csv.gz"
    if cache_file.exists():
        logger.info(f"Loading cached broker daily features from {cache_file}")
        return pd.read_csv(cache_file)

    fs_dir = open_data_dir / "floorsheet"
    files = sorted(fs_dir.glob("floorsheet_*.csv"))
    logger.info(f"Aggregating {len(files)} floorsheet files (streaming day-by-day for low RAM)...")
    agg_frames: List[pd.DataFrame] = []
    for idx, f in enumerate(files, 1):
        try:
            date_str = f.stem.replace("floorsheet_", "")
            df = pd.read_csv(f, usecols=["symbol", "buyer", "seller", "quantity", "amount", "date"])
            agg = aggregate_floorsheet_df(df, default_date=date_str)
            if not agg.empty:
                agg_frames.append(agg)
            if idx % 100 == 0:
                logger.info(f"  Processed {idx}/{len(files)} floorsheet files...")
        except Exception as e:
            logger.debug(f"Skipping {f.name}: {e}")
            continue

    if not agg_frames:
        return pd.DataFrame()

    merged = pd.concat(agg_frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["date", "symbol"], keep="last").sort_values(["symbol", "date"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(cache_file, index=False, compression="gzip")
    logger.info(f"Cached {len(merged)} broker daily rows to {cache_file}")
    return merged


def load_local_repo_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Load daily snapshots collected by nepse-api under data/."""
    # 1. Daily prices
    price_frames: List[pd.DataFrame] = []
    for f in sorted((data_dir / "live").glob("*_today_prices.csv")):
        date_str = f.name[:10]
        df = pd.read_csv(f)
        if df.empty or "symbol" not in df.columns:
            continue
        sub = pd.DataFrame({
            "date": date_str,
            "symbol": df["symbol"].astype(str).str.strip().str.upper(),
            "open": pd.to_numeric(df.get("open"), errors="coerce"),
            "high": pd.to_numeric(df.get("high"), errors="coerce"),
            "low": pd.to_numeric(df.get("low"), errors="coerce"),
            "close": pd.to_numeric(df.get("ltp"), errors="coerce"),
            "volume": pd.to_numeric(df.get("volume"), errors="coerce"),
        })
        price_frames.append(sub)
    local_ohlc = pd.concat(price_frames, ignore_index=True) if price_frames else pd.DataFrame()

    # 2. Indices
    idx_frames: List[pd.DataFrame] = []
    for f in sorted((data_dir / "live").glob("*_nepse_index.csv")):
        date_str = f.name[:10]
        df = pd.read_csv(f)
        if df.empty:
            continue
        if "index_name" in df.columns:
            nepse_rows = df[df["index_name"].astype(str).str.upper() == "NEPSE INDEX"]
        else:
            nepse_rows = df.iloc[[0]]
        if not nepse_rows.empty:
            val = pd.to_numeric(nepse_rows.iloc[-1]["index_value"], errors="coerce")
            if pd.notna(val):
                idx_frames.append(pd.DataFrame({"date": [date_str], "idx_close": [float(val)]}))
    local_idx = pd.concat(idx_frames, ignore_index=True) if idx_frames else pd.DataFrame()

    # 3. Floorsheet (prefer compressed .csv.gz when both exist for the same date)
    fs_frames: List[pd.DataFrame] = []
    fs_by_date: Dict[str, Path] = {}
    for f in sorted((data_dir / "floorsheet").glob("*_floorsheet.csv")):
        fs_by_date[f.name[:10]] = f
    for f in sorted((data_dir / "floorsheet").glob("*_floorsheet.csv.gz")):
        fs_by_date[f.name[:10]] = f
    for date_str, f in sorted(fs_by_date.items()):
        df = pd.read_csv(f)
        agg = aggregate_floorsheet_df(df, default_date=date_str)
        if not agg.empty:
            fs_frames.append(agg)
    local_fs = pd.concat(fs_frames, ignore_index=True) if fs_frames else pd.DataFrame()

    # 4. Company -> Sector mapping
    sector_map: Dict[str, str] = {}
    comp_file = data_dir / "company" / "companies.csv"
    if comp_file.exists():
        cdf = pd.read_csv(comp_file)
        if "symbol" in cdf.columns and "sector" in cdf.columns:
            for _, row in cdf.dropna(subset=["symbol", "sector"]).iterrows():
                sector_map[str(row["symbol"]).strip().upper()] = str(row["sector"]).strip()

    return local_ohlc, local_idx, local_fs, sector_map


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(window, min_periods=window).mean()
    avg_loss = loss.rolling(window, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_features(
    ohlc_df: pd.DataFrame,
    idx_df: pd.DataFrame,
    broker_df: pd.DataFrame,
    sector_map: Dict[str, str],
    sector_encoder: Optional[Dict[str, int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Compute leak-free daily features for all stocks."""
    df = ohlc_df.copy()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates(subset=["date", "symbol"], keep="last")
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["close"] > 0].copy()

    g = df.groupby("symbol", group_keys=False)

    # Past returns
    df["ret_1d"] = g["close"].pct_change(1)
    df["ret_3d"] = g["close"].pct_change(3)
    df["ret_5d"] = g["close"].pct_change(5)
    df["ret_10d"] = g["close"].pct_change(10)
    df["ret_20d"] = g["close"].pct_change(20)
    df["abs_ret_1d"] = df["ret_1d"].abs()

    # Moving averages & distances
    sma5 = g["close"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    sma20 = g["close"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    sma50 = g["close"].transform(lambda s: s.rolling(50, min_periods=20).mean())
    df["dist_sma5"] = (df["close"] - sma5) / sma5.replace(0, np.nan)
    df["dist_sma20"] = (df["close"] - sma20) / sma20.replace(0, np.nan)
    df["dist_sma50"] = (df["close"] - sma50) / sma50.replace(0, np.nan)
    df["sma5_vs_sma20"] = (sma5 - sma20) / sma20.replace(0, np.nan)

    # Volatility & candle structure
    df["volatility_5d"] = g["ret_1d"].transform(lambda s: s.rolling(5, min_periods=3).std())
    df["volatility_20d"] = g["ret_1d"].transform(lambda s: s.rolling(20, min_periods=10).std())
    df["intraday_range"] = (df["high"] - df["low"]) / df["open"].replace(0, np.nan)
    hl_span = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_position"] = ((df["close"] - df["low"]) / hl_span).fillna(0.5).clip(0.0, 1.0)
    prev_close = g["close"].shift(1)
    df["gap_1d"] = (df["open"] - prev_close) / prev_close.replace(0, np.nan)

    # Volume ratios
    vol_sma5 = g["volume"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    vol_sma20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    df["vol_ratio_5d"] = df["volume"] / vol_sma5.replace(0, np.nan)
    df["vol_ratio_20d"] = df["volume"] / vol_sma20.replace(0, np.nan)

    # RSI 14
    df["rsi_14"] = g["close"].transform(_compute_rsi)

    # Market breadth per day
    breadth = (
        df.assign(_adv=(df["ret_1d"] > 0).astype(float))
        .groupby("date", as_index=False)["_adv"]
        .mean()
        .rename(columns={"_adv": "breadth_adv_ratio"})
    )
    df = df.merge(breadth, on="date", how="left")

    # Benchmark index features
    if not idx_df.empty:
        idx = idx_df.copy()
        idx["date"] = idx["date"].astype(str).str.slice(0, 10)
        idx["idx_close"] = pd.to_numeric(idx["idx_close"], errors="coerce")
        idx = idx.dropna(subset=["date", "idx_close"]).drop_duplicates(subset=["date"], keep="last").sort_values("date")
        idx["idx_ret_1d"] = idx["idx_close"].pct_change(1)
        idx["idx_ret_5d"] = idx["idx_close"].pct_change(5)
        idx_sma20 = idx["idx_close"].rolling(20, min_periods=10).mean()
        idx["idx_dist_sma20"] = (idx["idx_close"] - idx_sma20) / idx_sma20.replace(0, np.nan)
        df = df.merge(idx[["date", "idx_ret_1d", "idx_ret_5d", "idx_dist_sma20"]], on="date", how="left")
    else:
        df["idx_ret_1d"] = np.nan
        df["idx_ret_5d"] = np.nan
        df["idx_dist_sma20"] = np.nan

    # Sector encoding
    df["sector"] = df["symbol"].map(sector_map).fillna("Unknown")
    if sector_encoder is None:
        unique_sectors = sorted(df["sector"].unique())
        sector_encoder = {sec: i for i, sec in enumerate(unique_sectors)}
    df["sector_code"] = df["sector"].map(sector_encoder).fillna(-1).astype(int)

    # Broker flow features
    if not broker_df.empty:
        bdf = broker_df.copy()
        bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
        bdf["symbol"] = bdf["symbol"].astype(str).str.strip().str.upper()
        bdf = bdf.drop_duplicates(subset=["date", "symbol"], keep="last").sort_values(["symbol", "date"])
        bg = bdf.groupby("symbol", group_keys=False)
        bdf["fs_imbalance_3d"] = bg["fs_buyer_seller_imbalance"].transform(lambda s: s.rolling(3, min_periods=1).mean())
        bdf["fs_imbalance_5d"] = bg["fs_buyer_seller_imbalance"].transform(lambda s: s.rolling(5, min_periods=1).mean())
        bdf["fs_top3_buyer_5d"] = bg["fs_top3_buyer_share"].transform(lambda s: s.rolling(5, min_periods=1).mean())
        df = df.merge(bdf, on=["date", "symbol"], how="left")

    for col in BROKER_FEATURES + ["fs_total_trades"]:
        if col not in df.columns:
            df[col] = np.nan

    return df, sector_encoder


def build_training_dataset(
    open_data_dir: Path,
    data_dir: Path,
    cache_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Build combined multi-year feature dataset + 5-day future targets."""
    ohlc_hist = load_open_data_ohlc(open_data_dir, cache_dir)
    idx_hist = load_open_data_index(open_data_dir, cache_dir)
    broker_hist = load_open_data_floorsheet(open_data_dir, cache_dir)

    local_ohlc, local_idx, local_fs, sector_map = load_local_repo_data(data_dir)

    ohlc_all = pd.concat([ohlc_hist, local_ohlc], ignore_index=True) if not local_ohlc.empty else ohlc_hist
    idx_all = pd.concat([idx_hist, local_idx], ignore_index=True) if not local_idx.empty else idx_hist
    broker_all = pd.concat([broker_hist, local_fs], ignore_index=True) if not local_fs.empty else broker_hist

    feat_df, sector_encoder = compute_features(ohlc_all, idx_all, broker_all, sector_map)

    # 5-day forward return target (for training/evaluation only)
    feat_df["future_close_5d"] = feat_df.groupby("symbol")["close"].shift(-5)
    feat_df["future_ret_5d"] = (feat_df["future_close_5d"] - feat_df["close"]) / feat_df["close"]
    feat_df["target_up_5d"] = (feat_df["future_ret_5d"] > 0.02).astype(float)
    feat_df.loc[feat_df["future_ret_5d"].isna(), "target_up_5d"] = np.nan

    return feat_df, sector_encoder
