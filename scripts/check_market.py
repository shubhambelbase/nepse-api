#!/usr/bin/env python3
"""Check if market is open - for GitHub Actions"""

import asyncio
import sys
sys.path.insert(0, 'src')

from nepse.client import NepseClient


async def main():
    async with NepseClient() as client:
        try:
            status = await client.get_market_open_status()
            # Handle both dict and list responses
            if isinstance(status, dict):
                is_open = status.get('isOpen', False) or status.get('marketOpen', False)
            else:
                is_open = False  # Empty list means closed
            print(f"Market open: {is_open}")
            print(f"Status: {status}")
            with open('market_status.txt', 'w') as f:
                f.write('true' if is_open else 'false')
        except Exception as e:
            print(f"Error checking market status: {e}")
            with open('market_status.txt', 'w') as f:
                f.write('true')


if __name__ == "__main__":
    asyncio.run(main())