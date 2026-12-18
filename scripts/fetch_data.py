#!/usr/bin/env python3
"""Fetch all NEPSE data - for GitHub Actions."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import fetch_all_data
from nepse.client import NepseClient
from nepse.storage import CSVStorage


async def main():
    storage = CSVStorage("data")
    async with NepseClient() as client:
        saved = await fetch_all_data(storage, client)

    if not saved:
        print("ERROR: Zero datasets were saved from NEPSE API.")
        sys.exit(1)

    print(f"Done! Saved datasets: {saved}")


if __name__ == "__main__":
    asyncio.run(main())
