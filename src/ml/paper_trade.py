"""
Real-Life NEPSE Paper Trading Simulator (Rs. 1,00,000 Starting Capital).

Models realistic Nepali retail stock trading rules:
  - Regular board lot multiples of 10 kitta (>= 10 shares, no fractional shares)
  - Broker Commission slab (0.36% up to 50k, 0.33% 50k-5L, etc., min Rs. 10)
  - SEBON Fee (0.015%) + CDSC DP Charge (Rs. 25 per trade)
  - Individual Capital Gains Tax (5.0% <= 365d, 3.75% > 365d) on net profit only
  - T+2 Demat share lock: bought shares cannot be sold until 2 NEPSE trading days later
  - T+2 Cash settlement: sold cash waits 2 NEPSE trading days before reuse

Simulates both:
  1. Live Paper Portfolio (2026-12-18 onward, using daily saved AI signals)
  2. Recent 2026 Paper Replay (last ~20 unseen 2026 trading days)
Outputs under data/latest/:
  - paper_trades.csv
  - paper_positions.csv
  - paper_summary.json
"""

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from .features import compute_features, load_local_repo_data

logger = logging.getLogger(__name__)

STARTING_CAPITAL = 100_000.0
LOT_SIZE = 10
SLOT_BUDGET = 25_000.0
MAX_SLOTS_NORMAL = 4
MAX_SLOTS_CAUTIOUS = 2
STRONG_SCORE_THRESHOLD = 50.0
MIN_EQUITY_SCORE = 38.0
TAKE_PROFIT_PCT = 5.0
STOP_LOSS_PCT = -4.0
TIME_EXIT_DAYS = 5
MAX_HOLD_DAYS = 7
DEMAT_SETTLE_DAYS = 2  # T+2 for shares to credit to MeroShare Demat
CASH_SETTLE_DAYS = 2   # T+2 for sale proceeds to reach bank/broker balance


def calc_nepse_fees(
    amount: float,
    side: str,
    buy_cost_basis: float = 0.0,
    holding_days: int = 5,
) -> Dict[str, float]:
    """Compute official NEPSE broker commission, SEBON fee, DP charge, and CGT."""
    if amount <= 0:
        return {
            "broker_fee": 0.0,
            "sebon_fee": 0.0,
            "dp_fee": 0.0,
            "cgt_tax": 0.0,
            "total_charges": 0.0,
        }

    if amount <= 50_000:
        rate = 0.0036
    elif amount <= 500_000:
        rate = 0.0033
    elif amount <= 2_000_000:
        rate = 0.0031
    elif amount <= 10_000_000:
        rate = 0.0027
    else:
        rate = 0.0024

    broker_fee = round(max(10.0, amount * rate), 2)
    sebon_fee = round(amount * 0.00015, 2)
    dp_fee = 25.00
    cgt_tax = 0.0

    if side == "SELL":
        net_before_cgt = amount - broker_fee - sebon_fee - dp_fee
        net_gain = net_before_cgt - buy_cost_basis
        if net_gain > 0:
            cgt_rate = 0.0375 if holding_days > 365 else 0.05
            cgt_tax = round(net_gain * cgt_rate, 2)

    total_charges = round(broker_fee + sebon_fee + dp_fee + cgt_tax, 2)
    return {
        "broker_fee": broker_fee,
        "sebon_fee": sebon_fee,
        "dp_fee": dp_fee,
        "cgt_tax": cgt_tax,
        "total_charges": total_charges,
    }


def _filter_tradeable_equities(df: pd.DataFrame) -> pd.DataFrame:
    """Keep liquid regular public equities (skip bonds, funds, promoter shares)."""
    if df.empty:
        return df
    sec = df["sector"].astype(str).str.lower()
    sym = df["symbol"].astype(str).str.strip().str.upper()
    close = pd.to_numeric(df["close"], errors="coerce")
    vol = pd.to_numeric(df["volume"], errors="coerce")

    excluded = (
        sec.str.contains("debenture|mutual fund|preference|unknown", na=False)
        | sym.str.contains(r"\d+$", regex=True)
        | (close.isna())
        | (close < 50.0)
        | (close > 2200.0)  # Cannot buy 10 kitta inside ~25k slot budget above ~2,200
        | (vol.isna())
        | (vol < 200)
    )
    return df[~excluded].copy()


def _estimate_affordable_kitta(price: float, cash_budget: float) -> int:
    """Return max multiples of 10 kitta affordable including buy commission, SEBON, and Rs. 25 DP."""
    if price <= 0 or cash_budget < (price * LOT_SIZE + 40.0):
        return 0
    raw_kitta = int(math.floor((cash_budget - 30.0) / (price * 1.004) / LOT_SIZE)) * LOT_SIZE
    while raw_kitta >= LOT_SIZE:
        gross = raw_kitta * price
        fees = calc_nepse_fees(gross, "BUY")
        if gross + fees["total_charges"] <= cash_budget:
            return raw_kitta
        raw_kitta -= LOT_SIZE
    return 0


def _simulate_account(
    mode: str,
    day_signals: List[Tuple[str, pd.DataFrame]],
    trading_dates: List[str],
    date_to_idx: Dict[str, int],
    price_lookup: Dict[Tuple[str, str], float],
) -> Tuple[List[Dict], List[Dict], Dict]:
    """Run deterministic T+2 NEPSE paper trading over a sequence of (date, signal_df) days."""
    if not day_signals:
        empty_summary = {
            "starting_capital": STARTING_CAPITAL,
            "total_equity": STARTING_CAPITAL,
            "available_cash": STARTING_CAPITAL,
            "pending_cash": 0.0,
            "holdings_value": 0.0,
            "net_pnl": 0.0,
            "net_return_pct": 0.0,
            "total_fees_paid": 0.0,
            "total_cgt_paid": 0.0,
            "total_trades": 0,
            "buy_trades": 0,
            "sell_trades": 0,
            "winning_sells": 0,
            "losing_sells": 0,
            "win_rate_pct": None,
            "avg_hold_days": None,
            "avg_cash_settle_days": None,
            "open_positions_count": 0,
            "pending_cash_count": 0,
            "pending_settlements": [],
            "equity_curve": [],
        }
        return [], [], empty_summary

    available_cash = STARTING_CAPITAL
    positions: List[Dict] = []
    pending_cash_queue: List[Dict] = []
    trade_logs: List[Dict] = []
    equity_curve: List[Dict] = []

    trade_seq = 1
    total_broker_sebon_dp = 0.0
    total_cgt_paid = 0.0
    sell_hold_days: List[int] = []
    cash_settle_durations: List[int] = []
    winning_sells = 0
    losing_sells = 0

    for d_str, sig_df in day_signals:
        d_idx = date_to_idx.get(d_str)
        if d_idx is None:
            continue

        # 1. Unlock T+2 cash settlements whose release trading day has arrived
        still_pending: List[Dict] = []
        for item in pending_cash_queue:
            if d_idx >= item["release_idx"]:
                available_cash = round(available_cash + item["amount"], 2)
                for tr in trade_logs:
                    if tr["trade_id"] == item["trade_id"]:
                        tr["settlement_status"] = "Settled Cash"
                        tr["settlement_date"] = d_str
            else:
                days_done = d_idx - item["sell_idx"]
                for tr in trade_logs:
                    if tr["trade_id"] == item["trade_id"]:
                        tr["settlement_status"] = f"Pending Cash ({days_done}/{CASH_SETTLE_DAYS}d)"
                still_pending.append(item)
        pending_cash_queue = still_pending

        # Refresh today's signal score lookup for held positions
        score_map: Dict[str, float] = {}
        if not sig_df.empty:
            for row in sig_df.itertuples(index=False):
                s = str(row.symbol).strip().upper()
                val = pd.to_numeric(getattr(row, "combined_score", np.nan), errors="coerce")
                if pd.notna(val):
                    score_map[s] = float(val)

        # 2. Check existing positions: update Demat status & evaluate real-life sell triggers
        sold_today = set()
        remaining_positions: List[Dict] = []
        for pos in positions:
            sym = pos["symbol"]
            cur_price = price_lookup.get((d_str, sym))
            if cur_price is not None and cur_price > 0:
                pos["last_price"] = cur_price
            mkt_price = pos["last_price"]

            held_days = d_idx - pos["buy_idx"]
            pos["holding_days"] = held_days
            pos["demat_settled"] = held_days >= DEMAT_SETTLE_DAYS

            # Update share settlement status on original BUY log
            for tr in trade_logs:
                if tr["trade_id"] == pos["buy_trade_id"]:
                    if pos["demat_settled"]:
                        tr["settlement_status"] = "Settled in Demat"
                    else:
                        tr["settlement_status"] = f"Demat Lock ({held_days}/{DEMAT_SETTLE_DAYS}d)"

            # Estimate net return if sold today (including sell fees + tax)
            gross_now = pos["kitta"] * mkt_price
            est_fees = calc_nepse_fees(gross_now, "SELL", pos["total_buy_cost"], held_days)
            est_net_proceeds = gross_now - est_fees["total_charges"]
            est_pnl = est_net_proceeds - pos["total_buy_cost"]
            est_pnl_pct = (est_pnl / pos["total_buy_cost"]) * 100.0 if pos["total_buy_cost"] > 0 else 0.0

            sell_reason = ""
            if pos["demat_settled"] and cur_price is not None and cur_price > 0:
                cur_ai = score_map.get(sym, pos["ai_score"])
                if est_pnl_pct >= TAKE_PROFIT_PCT:
                    sell_reason = f"Take profit reached ({est_pnl_pct:+.1f}% net after fees)"
                elif est_pnl_pct <= STOP_LOSS_PCT:
                    sell_reason = f"Stop-loss triggered ({est_pnl_pct:+.1f}% net after fees)"
                elif held_days >= MAX_HOLD_DAYS:
                    sell_reason = f"7-day swing cycle exit ({est_pnl_pct:+.1f}%)"
                elif held_days >= TIME_EXIT_DAYS and (est_pnl_pct >= 2.0 or cur_ai < pos["ai_score"] - 4.0):
                    sell_reason = f"5-day target/rotation exit ({est_pnl_pct:+.1f}%)"

            if sell_reason:
                fees = calc_nepse_fees(gross_now, "SELL", pos["total_buy_cost"], held_days)
                net_proceeds = round(gross_now - fees["total_charges"], 2)
                realized_pnl = round(net_proceeds - pos["total_buy_cost"], 2)
                realized_pnl_pct = round((realized_pnl / pos["total_buy_cost"]) * 100.0, 2)

                total_broker_sebon_dp += fees["broker_fee"] + fees["sebon_fee"] + fees["dp_fee"]
                total_cgt_paid += fees["cgt_tax"]
                sell_hold_days.append(held_days)
                cash_settle_durations.append(CASH_SETTLE_DAYS)
                if realized_pnl > 0:
                    winning_sells += 1
                else:
                    losing_sells += 1

                release_idx = d_idx + CASH_SETTLE_DAYS
                release_date = trading_dates[release_idx] if release_idx < len(trading_dates) else f"T+{CASH_SETTLE_DAYS} trading days"
                sold_today.add(sym)
                t_id = f"{mode[:1].upper()}-{trade_seq:03d}"
                trade_seq += 1

                trade_logs.append({
                    "mode": mode,
                    "trade_id": t_id,
                    "action": "SELL",
                    "trade_date": d_str,
                    "symbol": sym,
                    "sector": pos["sector"],
                    "kitta": pos["kitta"],
                    "price": round(mkt_price, 2),
                    "gross_amount": round(gross_now, 2),
                    "broker_fee": fees["broker_fee"],
                    "sebon_fee": fees["sebon_fee"],
                    "dp_fee": fees["dp_fee"],
                    "cgt_tax": fees["cgt_tax"],
                    "total_charges": fees["total_charges"],
                    "net_cash_flow": net_proceeds,
                    "settlement_date": release_date,
                    "settlement_days": CASH_SETTLE_DAYS,
                    "settlement_status": f"Pending Cash (0/{CASH_SETTLE_DAYS}d)",
                    "ai_score": round(score_map.get(sym, pos["ai_score"]), 1),
                    "reason": sell_reason,
                    "realized_pnl": realized_pnl,
                    "realized_pnl_pct": realized_pnl_pct,
                })
                pending_cash_queue.append({
                    "trade_id": t_id,
                    "symbol": sym,
                    "amount": net_proceeds,
                    "sell_date": d_str,
                    "sell_idx": d_idx,
                    "release_idx": release_idx,
                    "expected_release": release_date,
                })
            else:
                remaining_positions.append(pos)

        positions = remaining_positions

        # 3. Consider new BUY orders with currently available cash
        equities = _filter_tradeable_equities(sig_df)
        if not equities.empty:
            equities["combined_score"] = pd.to_numeric(equities["combined_score"], errors="coerce")
            equities["broker_up_prob"] = pd.to_numeric(equities.get("broker_up_prob"), errors="coerce")
            equities = equities.dropna(subset=["combined_score"]).sort_values(
                ["combined_score", "broker_up_prob"], ascending=[False, False]
            )
            top_score = float(equities["combined_score"].iloc[0]) if not equities.empty else 0.0
            max_slots = MAX_SLOTS_NORMAL if top_score >= STRONG_SCORE_THRESHOLD else MAX_SLOTS_CAUTIOUS
            held_syms = {p["symbol"] for p in positions}

            for _, row in equities.iterrows():
                if len(positions) >= max_slots:
                    break
                if available_cash < 3_000.0:
                    break
                sym = str(row["symbol"]).strip().upper()
                if sym in held_syms or sym in sold_today:
                    continue
                score = float(row["combined_score"])
                if score < MIN_EQUITY_SCORE:
                    continue

                price = float(row["close"])
                slot_cap = min(available_cash, SLOT_BUDGET)
                kitta = _estimate_affordable_kitta(price, slot_cap)
                if kitta < LOT_SIZE:
                    continue

                gross_buy = round(kitta * price, 2)
                fees = calc_nepse_fees(gross_buy, "BUY")
                total_cost = round(gross_buy + fees["total_charges"], 2)
                if total_cost > available_cash:
                    continue

                available_cash = round(available_cash - total_cost, 2)
                total_broker_sebon_dp += fees["total_charges"]
                held_syms.add(sym)

                demat_idx = d_idx + DEMAT_SETTLE_DAYS
                demat_date = trading_dates[demat_idx] if demat_idx < len(trading_dates) else f"T+{DEMAT_SETTLE_DAYS} trading days"
                t_id = f"{mode[:1].upper()}-{trade_seq:03d}"
                trade_seq += 1

                b_prob = pd.to_numeric(row.get("broker_up_prob"), errors="coerce")
                m_prob = pd.to_numeric(row.get("master_up_prob"), errors="coerce")
                buy_reason = (
                    f"AI {score:.1f}% (Broker {b_prob:.1f}% / Master {m_prob:.1f}%)"
                    if pd.notna(b_prob) and pd.notna(m_prob)
                    else f"AI Score {score:.1f}% · Regular 10-kitta lot"
                )

                trade_logs.append({
                    "mode": mode,
                    "trade_id": t_id,
                    "action": "BUY",
                    "trade_date": d_str,
                    "symbol": sym,
                    "sector": str(row.get("sector", "Unknown")),
                    "kitta": kitta,
                    "price": round(price, 2),
                    "gross_amount": gross_buy,
                    "broker_fee": fees["broker_fee"],
                    "sebon_fee": fees["sebon_fee"],
                    "dp_fee": fees["dp_fee"],
                    "cgt_tax": 0.0,
                    "total_charges": fees["total_charges"],
                    "net_cash_flow": -total_cost,
                    "settlement_date": demat_date,
                    "settlement_days": DEMAT_SETTLE_DAYS,
                    "settlement_status": f"Demat Lock (0/{DEMAT_SETTLE_DAYS}d)",
                    "ai_score": round(score, 1),
                    "reason": buy_reason,
                    "realized_pnl": None,
                    "realized_pnl_pct": None,
                })

                positions.append({
                    "mode": mode,
                    "buy_trade_id": t_id,
                    "symbol": sym,
                    "sector": str(row.get("sector", "Unknown")),
                    "buy_date": d_str,
                    "buy_idx": d_idx,
                    "demat_settle_date": demat_date,
                    "kitta": kitta,
                    "buy_price": round(price, 2),
                    "total_buy_cost": total_cost,
                    "last_price": round(price, 2),
                    "holding_days": 0,
                    "demat_settled": False,
                    "ai_score": round(score, 1),
                })

        # 4. Record end-of-day portfolio valuation
        holdings_val = round(sum(p["kitta"] * p["last_price"] for p in positions), 2)
        pending_cash_amt = round(sum(x["amount"] for x in pending_cash_queue), 2)
        total_equity = round(available_cash + pending_cash_amt + holdings_val, 2)
        equity_curve.append({
            "date": d_str,
            "total_equity": total_equity,
            "available_cash": round(available_cash, 2),
            "pending_cash": pending_cash_amt,
            "holdings_value": holdings_val,
        })

    # Format final open positions rows
    latest_date = day_signals[-1][0]
    latest_idx = date_to_idx.get(latest_date, 0)
    pos_rows: List[Dict] = []
    for p in positions:
        mkt_val = round(p["kitta"] * p["last_price"], 2)
        unr_pnl = round(mkt_val - p["total_buy_cost"], 2)
        unr_pct = round((unr_pnl / p["total_buy_cost"]) * 100.0, 2) if p["total_buy_cost"] > 0 else 0.0
        elapsed = latest_idx - p["buy_idx"]
        status = (
            "Settled in Demat (Ready to Sell)"
            if elapsed >= DEMAT_SETTLE_DAYS
            else f"Locked in T+2 Demat ({elapsed}/{DEMAT_SETTLE_DAYS}d)"
        )
        pos_rows.append({
            "mode": mode,
            "symbol": p["symbol"],
            "sector": p["sector"],
            "buy_date": p["buy_date"],
            "demat_settle_date": p["demat_settle_date"],
            "kitta": p["kitta"],
            "buy_price": p["buy_price"],
            "cost_basis_incl_fees": p["total_buy_cost"],
            "current_price": round(p["last_price"], 2),
            "market_value": mkt_val,
            "unrealized_pnl": unr_pnl,
            "unrealized_pnl_pct": unr_pct,
            "holding_days": elapsed,
            "share_status": status,
            "ai_score_then": p["ai_score"],
        })

    holdings_value = round(sum(r["market_value"] for r in pos_rows), 2)
    pending_cash_total = round(sum(x["amount"] for x in pending_cash_queue), 2)
    total_equity = round(available_cash + pending_cash_total + holdings_value, 2)
    net_pnl = round(total_equity - STARTING_CAPITAL, 2)
    net_return_pct = round((net_pnl / STARTING_CAPITAL) * 100.0, 2)
    sell_count = winning_sells + losing_sells

    summary = {
        "starting_capital": STARTING_CAPITAL,
        "start_date": day_signals[0][0],
        "latest_date": latest_date,
        "total_equity": total_equity,
        "available_cash": round(available_cash, 2),
        "pending_cash": pending_cash_total,
        "holdings_value": holdings_value,
        "net_pnl": net_pnl,
        "net_return_pct": net_return_pct,
        "total_fees_paid": round(total_broker_sebon_dp, 2),
        "total_cgt_paid": round(total_cgt_paid, 2),
        "total_trades": len(trade_logs),
        "buy_trades": sum(1 for t in trade_logs if t["action"] == "BUY"),
        "sell_trades": sell_count,
        "winning_sells": winning_sells,
        "losing_sells": losing_sells,
        "win_rate_pct": round((winning_sells / sell_count) * 100.0, 1) if sell_count > 0 else None,
        "avg_hold_days": round(sum(sell_hold_days) / len(sell_hold_days), 1) if sell_hold_days else None,
        "avg_cash_settle_days": round(sum(cash_settle_durations) / len(cash_settle_durations), 1) if cash_settle_durations else None,
        "open_positions_count": len(pos_rows),
        "pending_cash_count": len(pending_cash_queue),
        "pending_settlements": [
            {
                "symbol": x["symbol"],
                "amount": x["amount"],
                "sell_date": x["sell_date"],
                "days_elapsed": latest_idx - x["sell_idx"],
                "days_required": CASH_SETTLE_DAYS,
                "expected_release": x["expected_release"],
            }
            for x in pending_cash_queue
        ],
        "equity_curve": equity_curve,
    }
    return list(reversed(trade_logs)), pos_rows, summary


def run_paper_trading(
    models_dir: Path = Path("models"),
    data_dir: Path = Path("data"),
) -> Dict:
    """Run both Live Paper Account and 2026 Replay Paper Account and save CSV/JSON outputs."""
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

    # 1. Live signals from data/summary/*_ai_signals.csv
    live_signals: List[Tuple[str, pd.DataFrame]] = []
    summary_files = sorted((data_dir / "summary").glob("*_ai_signals.csv"))
    for f in summary_files:
        try:
            df = pd.read_csv(f)
            if not df.empty:
                live_signals.append((f.name[:10], df))
        except Exception as e:
            logger.debug(f"Could not read {f}: {e}")

    live_trades, live_pos, live_summary = _simulate_account(
        mode="Live",
        day_signals=live_signals,
        trading_dates=trading_dates,
        date_to_idx=date_to_idx,
        price_lookup=price_lookup,
    )

    # 2. Recent 2026 Replay (~last 20 trading days with unseen broker + price history)
    replay_signals: List[Tuple[str, pd.DataFrame]] = []
    bundle_path = models_dir / "nepse_models.joblib"
    if bundle_path.exists() and len(trading_dates) > 25:
        bundle = joblib.load(bundle_path)
        idx_all = pd.concat([idx_tail, local_idx], ignore_index=True) if not local_idx.empty else idx_tail
        broker_all = pd.concat([broker_tail, local_fs], ignore_index=True) if not local_fs.empty else broker_tail

        feat_df, _ = compute_features(
            ohlc_all, idx_all, broker_all, sector_map, sector_encoder=bundle["sector_encoder"]
        )
        live_date_set = {f.name[:10] for f in summary_files}
        eligible_dates = [
            d for d in trading_dates
            if d >= "2026-01-01" and d not in live_date_set
        ][-20:]

        for d in eligible_dates:
            day_df = feat_df[(feat_df["date"] == d) & (feat_df["volume"] > 0) & (feat_df["close"] > 0)].copy()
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
            replay_signals.append((d, day_df))

    replay_trades, replay_pos, replay_summary = _simulate_account(
        mode="2026 Replay",
        day_signals=replay_signals,
        trading_dates=trading_dates,
        date_to_idx=date_to_idx,
        price_lookup=price_lookup,
    )

    out_dir = data_dir / "latest"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_trades = live_trades + replay_trades
    trade_cols = [
        "mode", "trade_id", "action", "trade_date", "symbol", "sector", "kitta", "price",
        "gross_amount", "broker_fee", "sebon_fee", "dp_fee", "cgt_tax", "total_charges",
        "net_cash_flow", "settlement_date", "settlement_days", "settlement_status",
        "ai_score", "reason", "realized_pnl", "realized_pnl_pct",
    ]
    trades_df = pd.DataFrame(all_trades, columns=trade_cols) if all_trades else pd.DataFrame(columns=trade_cols)
    trades_df.to_csv(out_dir / "paper_trades.csv", index=False)

    all_pos = live_pos + replay_pos
    pos_cols = [
        "mode", "symbol", "sector", "buy_date", "demat_settle_date", "kitta", "buy_price",
        "cost_basis_incl_fees", "current_price", "market_value", "unrealized_pnl",
        "unrealized_pnl_pct", "holding_days", "share_status", "ai_score_then",
    ]
    pos_df = pd.DataFrame(all_pos, columns=pos_cols) if all_pos else pd.DataFrame(columns=pos_cols)
    pos_df.to_csv(out_dir / "paper_positions.csv", index=False)

    summary = {
        "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "latest_market_date": trading_dates[-1] if trading_dates else None,
        "rules": {
            "starting_capital": STARTING_CAPITAL,
            "lot_size": LOT_SIZE,
            "max_per_stock_budget": SLOT_BUDGET,
            "demat_settlement": f"T+{DEMAT_SETTLE_DAYS} trading days (shares locked until Demat credit)",
            "cash_settlement": f"T+{CASH_SETTLE_DAYS} trading days (sale cash locked until settlement)",
            "fees": "Broker 0.36%/0.33% (min Rs. 10) + SEBON 0.015% + DP Rs. 25 + CGT 5% short-term on profit",
            "sell_triggers": f"Take profit >= +{TAKE_PROFIT_PCT}%, Stop loss <= {STOP_LOSS_PCT}%, or 5-7d rotation after T+2",
        },
        "live": live_summary,
        "replay_2026": replay_summary,
    }
    (out_dir / "paper_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        f"Paper trading updated: Live equity=Rs.{live_summary['total_equity']:,.2f} ({live_summary['total_trades']} trades), "
        f"2026 Replay equity=Rs.{replay_summary['total_equity']:,.2f} ({replay_summary['total_trades']} trades)"
    )
    return summary
