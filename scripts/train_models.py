#!/usr/bin/env python3
"""Train all 4 NEPSE AI models locally using historical + recent data."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ml.train import train_all_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def main():
    _, metrics = train_all_models()
    print("\n=== TRAINING COMPLETE ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
