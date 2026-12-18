#!/usr/bin/env python3
"""Check if NEPSE market is open - for GitHub Actions."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from nepse.client import NepseClient


async def main():
    async with NepseClient() as client:
        status = await client.get_market_open_status()
        if isinstance(status, dict):
            raw_state = str(status.get("isOpen", "")).strip().upper()
            is_open = raw_state in ("OPEN", "HALT", "TRUE", "1")
        else:
            is_open = False

        print(f"Market open: {is_open}")
        print(f"Status: {status}")
        Path("market_status.txt").write_text("true" if is_open else "false", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
