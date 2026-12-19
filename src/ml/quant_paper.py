"""
NEPSE 9-Page Quant Strategy Paper Trading Engine (Rs. 1,00,000 Starting Capital).

Adapts the quantitative principles from:
  "How to Use Quant Methods to Win on Prediction Markets" (sections 01-19)
strictly onto real Nepal Stock Exchange (NEPSE) rules, while keeping the
existing AI models and existing paper_trade.py completely untouched.

Quant rules applied:
  - 01 Log Odds: score & combine probabilities in log odds, not raw %
  - 03 Log-Odds Blend: blend model estimate with NEPSE market baseline (w=0.30)
  - 04 Extremize Independent Models: combine trend, broker, and master models
  - 07 Uncertainty Shrinkage: pull extreme odds toward 50% when vol spikes
  - 11 Full Fee Hurdle: exact buy+sell Broker slab, SEBON 0.015%, DP Rs.25, CGT 5%/3.75%
  - 18 Quarter-Kelly Sizing + KL Divergence Growth G* ranking
  - 19 Correlated Sector Cap: max 30% of equity in any single NEPSE sector

Real NEPSE rules modeled:
  - Regular board lot: multiples of 10 kitta (>= 10 shares, integer only)
  - Circuit breaker guard: skip stocks already locked near +/-10% daily move
  - T+2 Demat lock: shares cannot be sold until 2 NEPSE working days (Sun-Thu)
  - T+2 Cash settlement: sold cash takes 2 NEPSE working days to return
  - Capital recovery: exact break-even price, break-even %, & estimated days to get money back

Outputs under data/latest/:
  - quant_paper_summary.json
  - quant_paper_positions.csv
  - quant_paper_trades.csv
  - quant_paper_decisions.csv
"""

from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .paper_trade import (
    CASH_SETTLE_DAYS,
    DEMAT_SETTLE_DAYS,
    LOT_SIZE,
    STARTING_CAPITAL,
    _filter_tradeable_equities,
    calc_nepse_fees,
)

logger = logging.getLogger(__name__)

# Quant hyperparameters (from the 9-page guide)
BLEND_WEIGHT = 0.30          # §03: w = 0.30 model + 0.70 market baseline
EXTREMIZE_A = 1.25           # §04: gentle extremizing across 3 AI models
KELLY_FRACTION = 0.25        # §18: quarter-Kelly safe zone
MAX_STOCK_PCT = 0.25         # Max 25% of equity in one stock (Rs. 25,000 on 1L)
MAX_SECTOR_PCT = 0.30        # §19: max 30% correlated sector exposure
MIN_TRADE_AMOUNT = 3_000.0   # Avoid tiny orders where flat Rs.25 DP crushes return
TAKE_PROFIT_PCT = 6.0        # Exit target (%)
STOP_LOSS_PCT = -4.0         # Risk stop (%)
CIRCUIT_GUARD_PCT = 9.0      # NEPSE daily circuit breaker is +/-10%
HOLD_EXIT_DAYS = 10          # Max holding period in NEPSE trading days
MIN_EDGE_HURDLE_PCT = 0.30   # Extra safety cushion above exact round-trip fees


def _clip_prob(p: float, lo: float = 0.01, hi: float = 0.99) -> float:
    if p is None or not math.isfinite(p):
        return 0.5
    return max(lo, min(hi, float(p)))


def log_odds(p: float) -> float:
    """§01: Convert probability to log odds."""
    c = _clip_prob(p, 0.01, 0.99)
    return math.log(c / (1.0 - c))


def from_log_odds(l: float) -> float:
    """§01: Convert log odds back to probability."""
    if not math.isfinite(l):
        return 0.5
    clamped = max(-20.0, min(20.0, float(l)))
    return 1.0 / (1.0 + math.exp(-clamped))


def blend_log_odds(p_model: float, p_market: float, w: float = BLEND_WEIGHT) -> float:
    """§03: Blend model probability with market baseline in log odds."""
    ww = max(0.0, min(1.0, float(w)))
    return from_log_odds(ww * log_odds(p_model) + (1.0 - ww) * log_odds(p_market))


def add_nepse_trading_days(start_iso: str, trading_days: int) -> str:
    """Add NEPSE working days (Sun=6, Mon=0, Tue=1, Wed=2, Thu=3; Fri/Sat closed)."""
    try:
        d = date.fromisoformat(str(start_iso)[:10])
    except ValueError:
        d = datetime.now(timezone.utc).date()
    added = 0
    while added < trading_days:
        d += timedelta(days=1)
        # In Python weekday(): Mon=0..Thu=3, Fri=4, Sat=5, Sun=6
        if d.weekday() in (6, 0, 1, 2, 3):
            added += 1
    return d.isoformat()


def trading_days_between(start_iso: str, end_iso: str) -> int:
    """Count NEPSE working days between two dates."""
    try:
        d0 = date.fromisoformat(str(start_iso)[:10])
        d1 = date.fromisoformat(str(end_iso)[:10])
    except ValueError:
        return 0
    if d1 <= d0:
        return 0
    count = 0
    cur = d0
    while cur < d1:
        cur += timedelta(days=1)
        if cur.weekday() in (6, 0, 1, 2, 3):
            count += 1
    return count


def calc_roundtrip_breakeven(buy_price: float, qty: int, holding_days: int = 5) -> Dict[str, Any]:
    """§11: Compute exact round-trip NEPSE fees, break-even sell price, and % gain needed."""
    gross_buy = float(buy_price) * int(qty)
    if gross_buy <= 0 or qty <= 0:
        return {
            "gross_buy": 0.0,
            "buy_charges": 0.0,
            "total_cost_basis": 0.0,
            "breakeven_price": 0.0,
            "breakeven_pct": 0.0,
            "roundtrip_fee_rs": 0.0,
            "roundtrip_fee_pct": 0.0,
            "buy_fee_detail": {},
            "sell_fee_at_be": {},
        }

    buy_fees = calc_nepse_fees(gross_buy, "BUY")
    total_cost_basis = gross_buy + buy_fees["total_charges"]

    # Binary search for exact sell price where net proceeds after sell fees == total_cost_basis.
    # (At exact break-even, net profit is 0 so CGT is Rs. 0.)
    lo = buy_price
    hi = buy_price * 1.15
    for _ in range(36):
        mid = (lo + hi) / 2.0
        gross_sell = mid * qty
        sell_fees = calc_nepse_fees(gross_sell, "SELL", buy_cost_basis=total_cost_basis, holding_days=holding_days)
        net_sell = gross_sell - sell_fees["total_charges"]
        if net_sell >= total_cost_basis:
            hi = mid
        else:
            lo = mid

    be_price = round(hi, 2)
    be_gross_sell = be_price * qty
    be_sell_fees = calc_nepse_fees(be_gross_sell, "SELL", buy_cost_basis=total_cost_basis, holding_days=holding_days)
    be_pct = ((be_price / buy_price) - 1.0) * 100.0
    rt_fee = round(buy_fees["total_charges"] + be_sell_fees["total_charges"], 2)
    rt_fee_pct = (rt_fee / gross_buy) * 100.0

    return {
        "gross_buy": round(gross_buy, 2),
        "buy_charges": buy_fees["total_charges"],
        "total_cost_basis": round(total_cost_basis, 2),
        "breakeven_price": be_price,
        "breakeven_pct": round(be_pct, 2),
        "roundtrip_fee_rs": rt_fee,
        "roundtrip_fee_pct": round(rt_fee_pct, 2),
        "buy_fee_detail": buy_fees,
        "sell_fee_at_be": be_sell_fees,
    }


def estimate_days_to_recover(breakeven_pct: float, ret_5d_pct: float, p_final: float) -> Dict[str, Any]:
    """Estimate realistic NEPSE trading days to recover fees & get cash back (incl. T+2)."""
    # Conservative expected daily return based on blended win prob and payoff (+6% / -4%)
    expected_5d_pct = (p_final * TAKE_PROFIT_PCT) + ((1.0 - p_final) * STOP_LOSS_PCT)
    # Blend slightly with recent 5d momentum (capped so noise cannot dominate)
    mom_5d = max(-4.0, min(4.0, float(ret_5d_pct) if math.isfinite(ret_5d_pct) else 0.0))
    daily_drift_pct = (0.75 * expected_5d_pct + 0.25 * mom_5d) / 5.0

    if daily_drift_pct <= 0.05:
        price_recovery_days = None  # Negative/flat edge: cannot reliably recover fees
        total_days_to_cash = None
    else:
        price_recovery_days = max(1, math.ceil(breakeven_pct / daily_drift_pct))
        total_days_to_cash = price_recovery_days + CASH_SETTLE_DAYS  # Add T+2 settlement

    return {
        "expected_5d_pct": round(expected_5d_pct, 2),
        "daily_drift_pct": round(daily_drift_pct, 3),
        "est_breakeven_trading_days": price_recovery_days,
        "est_cash_return_trading_days": total_days_to_cash,
        "t_plus_days": CASH_SETTLE_DAYS,
    }


def kelly_and_kl_stock(p_win: float, fee_pct: float) -> Dict[str, float]:
    """§18: Fractional Kelly & KL divergence growth G* for binary-framed +TP / -SL payoff."""
    p = _clip_prob(p_win, 0.01, 0.99)
    net_win = max(0.001, (TAKE_PROFIT_PCT - fee_pct) / 100.0)
    net_loss = max(0.001, (abs(STOP_LOSS_PCT) + fee_pct) / 100.0)
    # Break-even probability c (implied fair odds needed to break even after fees)
    c = net_loss / (net_win + net_loss)
    if p <= c:
        return {"p_breakeven": round(c, 4), "full_kelly": 0.0, "quarter_kelly": 0.0, "kl_growth": 0.0}
    # Standard general Kelly: (p * b - q) / b where b = net_win / net_loss
    b = net_win / net_loss
    full_kelly = max(0.0, (p * b - (1.0 - p)) / b)
    quarter_kelly = min(MAX_STOCK_PCT, full_kelly * KELLY_FRACTION)
    kl = p * math.log(p / c) + (1.0 - p) * math.log((1.0 - p) / (1.0 - c))
    return {
        "p_breakeven": round(c, 4),
        "full_kelly": round(full_kelly, 4),
        "quarter_kelly": round(quarter_kelly, 4),
        "kl_growth": round(max(0.0, kl), 5),
    }


def _score_signals(signals_df: pd.DataFrame) -> Tuple[List[Dict[str, Any]], float]:
    """Apply sections 01, 03, 04, 07, 11, 18 across all liquid NEPSE stocks."""
    liq = _filter_tradeable_equities(signals_df)
    if liq.empty:
        return [], 0.50

    # Market baseline probability = median master_up_prob across liquid equities today (§03)
    master_vals = pd.to_numeric(liq["master_up_prob"], errors="coerce").dropna() / 100.0
    market_baseline = float(master_vals.median()) if len(master_vals) else 0.50
    market_baseline = _clip_prob(market_baseline, 0.15, 0.85)

    scored: List[Dict[str, Any]] = []
    for _, row in liq.iterrows():
        sym = str(row.get("symbol", "")).strip().upper()
        sector = str(row.get("sector", "Unknown")).strip()
        close = float(pd.to_numeric(row.get("close"), errors="coerce") or 0.0)
        vol = float(pd.to_numeric(row.get("volume"), errors="coerce") or 0.0)
        vol_ratio = float(pd.to_numeric(row.get("vol_ratio_20d"), errors="coerce") or 1.0)
        ret_1d = float(pd.to_numeric(row.get("ret_1d_pct"), errors="coerce") or 0.0)
        ret_5d = float(pd.to_numeric(row.get("ret_5d_pct"), errors="coerce") or 0.0)
        imbal = float(pd.to_numeric(row.get("fs_buyer_seller_imbalance"), errors="coerce") or 0.0)

        # Gather independent AI model probabilities (§04)
        model_probs: List[float] = []
        for col in ("trend_up_prob", "broker_up_prob", "master_up_prob"):
            v = pd.to_numeric(row.get(col), errors="coerce")
            if pd.notna(v):
                model_probs.append(_clip_prob(float(v) / 100.0, 0.05, 0.95))

        if not model_probs or close <= 0:
            continue

        # Average in log-odds then gently extremize (§01 + §04)
        avg_l = sum(log_odds(p) for p in model_probs) / len(model_probs)
        p_ext = from_log_odds(avg_l * EXTREMIZE_A)

        # Uncertainty shrinkage toward 50% if volume ratio is extreme or fewer models available (§07)
        uncertainty_factor = 1.0
        if len(model_probs) < 3:
            uncertainty_factor *= 0.85
        if vol_ratio > 3.5 or vol_ratio < 0.25:
            uncertainty_factor *= 0.85
        p_model = from_log_odds(log_odds(p_ext) * uncertainty_factor)

        # Blend model with NEPSE market-wide baseline in log odds (§03)
        p_blend = blend_log_odds(p_model, market_baseline, w=BLEND_WEIGHT)

        # Representative 10-kitta or ~Rs.20k lot for exact NEPSE fee hurdle calculation (§11)
        rep_qty = max(LOT_SIZE, int(min(20_000.0, MAX_STOCK_PCT * STARTING_CAPITAL) // (close * LOT_SIZE)) * LOT_SIZE)
        if rep_qty < LOT_SIZE:
            rep_qty = LOT_SIZE
        be = calc_roundtrip_breakeven(close, rep_qty, holding_days=5)
        rec = estimate_days_to_recover(be["breakeven_pct"], ret_5d, p_blend)
        kk = kelly_and_kl_stock(p_blend, be["roundtrip_fee_pct"])

        # Expected net return after full NEPSE round-trip fees
        expected_net_5d_pct = rec["expected_5d_pct"] - be["roundtrip_fee_pct"]

        # Decision & exact human-readable skip reason
        verdict = "BUY"
        reason = f"Positive net edge (+{expected_net_5d_pct:.2f}% / 5d after {be['roundtrip_fee_pct']:.2f}% fees), KL {kk['kl_growth']:.4f}."

        if abs(ret_1d) >= CIRCUIT_GUARD_PCT:
            verdict = "SKIP"
            reason = f"Circuit breaker guard: moved {ret_1d:+.1f}% today (near NEPSE +/-10% limit)."
        elif close * LOT_SIZE > STARTING_CAPITAL * MAX_STOCK_PCT:
            verdict = "SKIP"
            reason = f"10 kitta costs Rs. {close * LOT_SIZE:,.0f}, above max Rs. {STARTING_CAPITAL * MAX_STOCK_PCT:,.0f} per stock."
        elif expected_net_5d_pct <= MIN_EDGE_HURDLE_PCT:
            verdict = "SKIP"
            reason = f"Expected 5d return ({rec['expected_5d_pct']:+.2f}%) does not beat {be['roundtrip_fee_pct']:.2f}% round-trip NEPSE fees + {MIN_EDGE_HURDLE_PCT:.2f}% buffer."
        elif kk["quarter_kelly"] <= 0:
            verdict = "SKIP"
            reason = f"Blended win odds ({p_blend*100:.1f}%) below fee-adjusted break-even odds ({kk['p_breakeven']*100:.1f}%)."
        elif rec["est_breakeven_trading_days"] is None:
            verdict = "SKIP"
            reason = "Expected drift is too flat/negative to reliably recover NEPSE fees."

        scored.append(
            {
                "symbol": sym,
                "sector": sector,
                "close": round(close, 2),
                "volume": int(vol),
                "ret_1d_pct": round(ret_1d, 2),
                "ret_5d_pct": round(ret_5d, 2),
                "broker_imbalance": round(imbal, 3),
                "models_used": len(model_probs),
                "market_baseline_pct": round(market_baseline * 100.0, 2),
                "model_ext_pct": round(p_model * 100.0, 2),
                "blended_prob_pct": round(p_blend * 100.0, 2),
                "breakeven_odds_pct": round(kk["p_breakeven"] * 100.0, 2),
                "breakeven_price": be["breakeven_price"],
                "breakeven_pct": be["breakeven_pct"],
                "roundtrip_fee_rs": be["roundtrip_fee_rs"],
                "roundtrip_fee_pct": be["roundtrip_fee_pct"],
                "expected_5d_pct": rec["expected_5d_pct"],
                "expected_net_5d_pct": round(expected_net_5d_pct, 2),
                "est_breakeven_days": rec["est_breakeven_trading_days"],
                "est_cash_return_days": rec["est_cash_return_trading_days"],
                "quarter_kelly_pct": round(kk["quarter_kelly"] * 100.0, 2),
                "kl_growth": kk["kl_growth"],
                "rep_qty": rep_qty,
                "verdict": verdict,
                "reason": reason,
            }
        )

    # §18: Rank candidates by KL divergence growth G*, then expected net edge
    scored.sort(key=lambda r: (0 if r["verdict"] == "BUY" else 1, -r["kl_growth"], -r["expected_net_5d_pct"]))
    return scored, market_baseline


def _load_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return default
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else default
    except (OSError, ValueError):
        return default


def _load_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
        return df.to_dict(orient="records")
    except Exception:
        return []


def run_quant_paper_trading(data_dir: Path | None = None) -> Dict[str, Any]:
    """Run one daily NEPSE 9-page quant paper-trading cycle using saved AI signals."""
    root = Path(__file__).resolve().parent.parent.parent
    latest_dir = Path(data_dir) if data_dir else (root / "data" / "latest")
    latest_dir.mkdir(parents=True, exist_ok=True)

    signals_path = latest_dir / "ai_signals.csv"
    summary_path = latest_dir / "quant_paper_summary.json"
    positions_path = latest_dir / "quant_paper_positions.csv"
    trades_path = latest_dir / "quant_paper_trades.csv"
    decisions_path = latest_dir / "quant_paper_decisions.csv"

    if not signals_path.exists():
        logger.warning("No ai_signals.csv found at %s; skipping quant paper trade.", signals_path)
        return {"ok": False, "error": "ai_signals.csv missing"}

    signals_df = pd.read_csv(signals_path)
    if signals_df.empty:
        return {"ok": False, "error": "ai_signals.csv empty"}

    today = str(signals_df["date"].iloc[0])[:10]
    price_map: Dict[str, float] = {}
    for _, r in signals_df.iterrows():
        s = str(r.get("symbol", "")).strip().upper()
        c = pd.to_numeric(r.get("close"), errors="coerce")
        if s and pd.notna(c) and float(c) > 0:
            price_map[s] = float(c)

    # Load persistent state
    default_state = {
        "starting_capital": STARTING_CAPITAL,
        "cash": STARTING_CAPITAL,
        "settling_lots": [],  # list of {amount, settle_date, symbol}
        "total_fees_paid": 0.0,
        "total_cgt_paid": 0.0,
        "created_date": today,
        "last_date": "",
        "equity_history": [],
    }
    state = _load_json(summary_path, default_state)
    positions = _load_csv_rows(positions_path)
    trades = _load_csv_rows(trades_path)

    cash = float(state.get("cash", STARTING_CAPITAL))
    settling_lots: List[Dict[str, Any]] = list(state.get("settling_lots") or [])
    total_fees = float(state.get("total_fees_paid", 0.0))
    total_cgt = float(state.get("total_cgt_paid", 0.0))
    already_ran_today = str(state.get("last_date", "")) == today

    # 1. Release T+2 settled cash that matured today or earlier
    remaining_lots = []
    for lot in settling_lots:
        if str(lot.get("settle_date", "")) <= today:
            cash += float(lot.get("amount", 0.0))
        else:
            remaining_lots.append(lot)
    settling_lots = remaining_lots

    # 2. Score every liquid NEPSE stock using the 9-page quant strategy
    decisions, market_baseline = _score_signals(signals_df)
    top_buy_count = sum(1 for d in decisions if d["verdict"] == "BUY")
    top_skip_count = sum(1 for d in decisions if d["verdict"] == "SKIP")

    # 3. Update & check exits for open positions (only once per new trading date)
    new_positions: List[Dict[str, Any]] = []
    for pos in positions:
        sym = str(pos.get("symbol", "")).upper()
        qty = int(float(pos.get("qty", 0)))
        buy_price = float(pos.get("buy_price", 0.0))
        cost_basis = float(pos.get("cost_basis", buy_price * qty))
        buy_date = str(pos.get("buy_date", today))[:10]
        demat_unlock = str(pos.get("demat_unlock_date", add_nepse_trading_days(buy_date, DEMAT_SETTLE_DAYS)))
        cur_price = price_map.get(sym, float(pos.get("current_price", buy_price)))
        held_td = trading_days_between(buy_date, today)
        be = calc_roundtrip_breakeven(buy_price, qty, holding_days=max(1, held_td))
        gross_val = cur_price * qty
        sell_fees = calc_nepse_fees(gross_val, "SELL", buy_cost_basis=cost_basis, holding_days=max(1, held_td))
        net_val = gross_val - sell_fees["total_charges"]
        net_pnl_pct = ((net_val / cost_basis) - 1.0) * 100.0 if cost_basis > 0 else 0.0
        can_sell = today >= demat_unlock

        exit_reason = None
        if not already_ran_today and can_sell:
            if net_pnl_pct >= TAKE_PROFIT_PCT:
                exit_reason = f"Take profit (+{net_pnl_pct:.2f}% net after fees/CGT)"
            elif net_pnl_pct <= STOP_LOSS_PCT:
                exit_reason = f"Stop loss ({net_pnl_pct:.2f}% net after fees/CGT)"
            elif held_td >= HOLD_EXIT_DAYS:
                exit_reason = f"Time exit ({held_td} trading days held)"

        if exit_reason:
            settle_dt = add_nepse_trading_days(today, CASH_SETTLE_DAYS)
            settling_lots.append({"amount": round(net_val, 2), "settle_date": settle_dt, "symbol": sym})
            total_fees += sell_fees["broker_fee"] + sell_fees["sebon_fee"] + sell_fees["dp_fee"]
            total_cgt += sell_fees["cgt_tax"]
            trades.append(
                {
                    "symbol": sym,
                    "sector": pos.get("sector", "Unknown"),
                    "buy_date": buy_date,
                    "sell_date": today,
                    "cash_return_date": settle_dt,
                    "trading_days_held": held_td,
                    "total_days_to_cash": held_td + CASH_SETTLE_DAYS,
                    "qty": qty,
                    "buy_price": round(buy_price, 2),
                    "sell_price": round(cur_price, 2),
                    "total_fees_rs": round(float(pos.get("buy_fees_rs", 0.0)) + sell_fees["total_charges"], 2),
                    "cgt_rs": sell_fees["cgt_tax"],
                    "net_pnl_rs": round(net_val - cost_basis, 2),
                    "net_pnl_pct": round(net_pnl_pct, 2),
                    "exit_reason": exit_reason,
                }
            )
        else:
            pos.update(
                {
                    "current_price": round(cur_price, 2),
                    "market_value_net": round(net_val, 2),
                    "unrealized_pnl_rs": round(net_val - cost_basis, 2),
                    "unrealized_pnl_pct": round(net_pnl_pct, 2),
                    "breakeven_price": be["breakeven_price"],
                    "breakeven_pct": be["breakeven_pct"],
                    "trading_days_held": held_td,
                    "demat_unlock_date": demat_unlock,
                    "status": "READY_TO_SELL" if can_sell else f"DEMAT_LOCKED_T2 ({demat_unlock})",
                }
            )
            new_positions.append(pos)

    positions = new_positions

    # 4. Open new trades (once per new trading date) obeying Quarter-Kelly & 30% Sector Cap (§18, §19)
    open_syms = {str(p.get("symbol", "")).upper() for p in positions}
    settling_total = sum(float(l.get("amount", 0.0)) for l in settling_lots)
    holdings_net = sum(float(p.get("market_value_net", p.get("cost_basis", 0.0))) for p in positions)
    total_equity = cash + settling_total + holdings_net

    sector_exposure: Dict[str, float] = {}
    for p in positions:
        sec = str(p.get("sector", "Unknown"))
        sector_exposure[sec] = sector_exposure.get(sec, 0.0) + float(p.get("cost_basis", 0.0))

    if not already_ran_today:
        for d in decisions:
            if d["verdict"] != "BUY":
                continue
            if d["symbol"] in open_syms:
                continue
            sec = d["sector"]
            max_sec_rs = total_equity * MAX_SECTOR_PCT
            cur_sec_rs = sector_exposure.get(sec, 0.0)
            sec_room = max(0.0, max_sec_rs - cur_sec_rs)

            kelly_budget = total_equity * (d["quarter_kelly_pct"] / 100.0)
            max_stock_rs = total_equity * MAX_STOCK_PCT
            budget = min(kelly_budget, max_stock_rs, sec_room, cash)
            price = float(d["close"])
            if budget < MIN_TRADE_AMOUNT or price <= 0:
                continue

            # Snap down to exact NEPSE 10-kitta board lot
            qty = int(budget // (price * LOT_SIZE)) * LOT_SIZE
            while qty >= LOT_SIZE:
                gross = qty * price
                buy_fees = calc_nepse_fees(gross, "BUY")
                if gross + buy_fees["total_charges"] <= cash:
                    break
                qty -= LOT_SIZE
            if qty < LOT_SIZE:
                continue

            gross_buy = qty * price
            buy_fees = calc_nepse_fees(gross_buy, "BUY")
            cost_basis = gross_buy + buy_fees["total_charges"]
            be = calc_roundtrip_breakeven(price, qty, holding_days=5)
            cash -= cost_basis
            total_fees += buy_fees["total_charges"]
            sector_exposure[sec] = cur_sec_rs + cost_basis
            open_syms.add(d["symbol"])

            demat_dt = add_nepse_trading_days(today, DEMAT_SETTLE_DAYS)
            positions.append(
                {
                    "symbol": d["symbol"],
                    "sector": sec,
                    "buy_date": today,
                    "demat_unlock_date": demat_dt,
                    "qty": qty,
                    "buy_price": round(price, 2),
                    "current_price": round(price, 2),
                    "buy_fees_rs": buy_fees["total_charges"],
                    "cost_basis": round(cost_basis, 2),
                    "market_value_net": round(gross_buy - buy_fees["total_charges"], 2),
                    "unrealized_pnl_rs": round(-be["roundtrip_fee_rs"], 2),
                    "unrealized_pnl_pct": round(-be["roundtrip_fee_pct"], 2),
                    "breakeven_price": be["breakeven_price"],
                    "breakeven_pct": be["breakeven_pct"],
                    "est_breakeven_days": d["est_breakeven_days"],
                    "est_cash_return_days": d["est_cash_return_days"],
                    "trading_days_held": 0,
                    "kl_growth": d["kl_growth"],
                    "blended_prob_pct": d["blended_prob_pct"],
                    "status": f"DEMAT_LOCKED_T2 ({demat_dt})",
                }
            )

    # Recompute final equity after any trades
    settling_total = round(sum(float(l.get("amount", 0.0)) for l in settling_lots), 2)
    holdings_net = round(sum(float(p.get("market_value_net", p.get("cost_basis", 0.0))) for p in positions), 2)
    total_equity = round(cash + settling_total + holdings_net, 2)
    pnl_rs = round(total_equity - STARTING_CAPITAL, 2)
    pnl_pct = round((pnl_rs / STARTING_CAPITAL) * 100.0, 2)

    history = list(state.get("equity_history") or [])
    if not history or str(history[-1].get("date", "")) != today:
        history.append({"date": today, "equity": total_equity, "cash": round(cash, 2)})
    else:
        history[-1] = {"date": today, "equity": total_equity, "cash": round(cash, 2)}
    history = history[-180:]

    wins = sum(1 for t in trades if float(t.get("net_pnl_rs", 0.0)) > 0)
    losses = sum(1 for t in trades if float(t.get("net_pnl_rs", 0.0)) <= 0)
    avg_cash_days = (
        round(sum(float(t.get("total_days_to_cash", 0)) for t in trades) / len(trades), 1)
        if trades
        else None
    )

    summary = {
        "ok": True,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "last_date": today,
        "created_date": state.get("created_date", today),
        "starting_capital": STARTING_CAPITAL,
        "cash": round(cash, 2),
        "settling_cash": settling_total,
        "settling_lots": settling_lots,
        "holdings_net": holdings_net,
        "total_equity": total_equity,
        "pnl_rs": pnl_rs,
        "pnl_pct": pnl_pct,
        "total_fees_paid": round(total_fees, 2),
        "total_cgt_paid": round(total_cgt, 2),
        "open_count": len(positions),
        "total_trades": len(trades),
        "wins": wins,
        "losses": losses,
        "avg_days_to_cash": avg_cash_days,
        "market_baseline_pct": round(market_baseline * 100.0, 2),
        "today_buy_candidates": top_buy_count,
        "today_skipped_count": top_skip_count,
        "rules": {
            "lot_size": LOT_SIZE,
            "demat_settle_days": DEMAT_SETTLE_DAYS,
            "cash_settle_days": CASH_SETTLE_DAYS,
            "cgt_short_pct": 5.0,
            "cgt_long_pct": 3.75,
            "sebon_pct": 0.015,
            "dp_charge_rs": 25.0,
            "max_sector_pct": MAX_SECTOR_PCT * 100.0,
            "kelly_fraction": KELLY_FRACTION,
            "blend_weight": BLEND_WEIGHT,
        },
        "positions": positions,
        "trades": trades[-50:],
        "top_decisions": decisions[:40],
        "equity_history": history,
    }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(positions).to_csv(positions_path, index=False) if positions else positions_path.write_text(
        "symbol,sector,buy_date,demat_unlock_date,qty,buy_price,current_price,cost_basis,market_value_net,unrealized_pnl_rs,unrealized_pnl_pct,breakeven_price,breakeven_pct,est_breakeven_days,est_cash_return_days,status\n",
        encoding="utf-8",
    )
    pd.DataFrame(trades).to_csv(trades_path, index=False) if trades else trades_path.write_text(
        "symbol,sector,buy_date,sell_date,cash_return_date,trading_days_held,total_days_to_cash,qty,buy_price,sell_price,total_fees_rs,cgt_rs,net_pnl_rs,net_pnl_pct,exit_reason\n",
        encoding="utf-8",
    )
    pd.DataFrame(decisions).to_csv(decisions_path, index=False)

    logger.info(
        "Quant paper trading updated (%s): equity=Rs.%.2f, open=%d, buy_candidates=%d, skipped=%d",
        today,
        total_equity,
        len(positions),
        top_buy_count,
        top_skip_count,
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    res = run_quant_paper_trading()
    print(
        f"Quant paper summary: equity=Rs.{res.get('total_equity', 0):,.2f}, "
        f"open={res.get('open_count', 0)}, buys={res.get('today_buy_candidates', 0)}, "
        f"skipped={res.get('today_skipped_count', 0)}"
    )
