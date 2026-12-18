#!/usr/bin/env python3
"""Run daily AI predictions using saved models in models/."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ml.predict import generate_daily_signals

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def main():
    df = generate_daily_signals()
    print(f"Generated AI signals for {df['date'].iloc[0]} ({len(df)} stocks)")


if __name__ == "__main__":
    main()
