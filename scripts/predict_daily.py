#!/usr/bin/env python3
"""Run daily AI predictions using saved models in models/."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ml.evaluate import evaluate_predictions
from ml.paper_trade import run_paper_trading
from ml.predict import generate_daily_signals
from ml.quant_paper import run_quant_paper_trading

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def main():
    df = generate_daily_signals()
    print(f"Generated AI signals for {df['date'].iloc[0]} ({len(df)} stocks)")
    summary = evaluate_predictions()
    print(f"Evaluated prediction accuracy: live={summary.get('live')} validation={summary.get('recent_validation')}")
    paper = run_paper_trading()
    live_p = paper.get("live", {})
    rep_p = paper.get("replay_2026", {})
    print(
        f"Paper trading updated: live_equity=Rs.{live_p.get('total_equity', 0):,.2f} ({live_p.get('total_trades', 0)} trades), "
        f"replay_equity=Rs.{rep_p.get('total_equity', 0):,.2f} ({rep_p.get('total_trades', 0)} trades)"
    )
    try:
        qp = run_quant_paper_trading()
        print(
            f"Quant paper trading updated: equity=Rs.{qp.get('total_equity', 0):,.2f}, "
            f"open={qp.get('open_count', 0)}, buys={qp.get('today_buy_candidates', 0)}, skipped={qp.get('today_skipped_count', 0)}"
        )
    except Exception as exc:
        print(f"Quant paper trading warning: {exc}")


if __name__ == "__main__":
    main()
