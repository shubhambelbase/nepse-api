#!/usr/bin/env python3
"""Fetch historical OHLCV data - for GitHub Actions (post-market)."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import fetch_historical_data
from nepse.client import NepseClient
from nepse.storage import CSVStorage


async def main():
    storage = CSVStorage("data")
    async with NepseClient() as client:
        saved_count = await fetch_historical_data(storage, client, limit=400)

    print(f"Historical fetch done! Saved {saved_count} symbols.")


if __name__ == "__main__":
    asyncio.run(main())
