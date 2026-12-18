#!/usr/bin/env python3
"""Test script to verify NEPSE client works against all core endpoints."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from nepse.client import NepseClient


async def test_client():
    """Test core NEPSE client endpoints."""
    print("Testing NEPSE Client...")

    async with NepseClient() as client:
        print("\n1. Testing authentication...")
        await client._refresh_token()
        print("   [OK] Authenticated successfully")
        print(f"   Token: {client._tokens.access_token[:50]}...")

        print("\n2. Testing market open status...")
        status = await client.get_market_open_status()
        print(f"   [OK] Market status: {status}")
        assert isinstance(status, dict) and "isOpen" in status

        print("\n3. Testing NEPSE index...")
        index = await client.get_nepse_index()
        print(f"   [OK] Indices: {len(index)}")
        assert len(index) > 0, "Expected non-empty NEPSE indices"

        print("\n4. Testing market summary...")
        summary = await client.get_market_summary()
        print(f"   [OK] Summary items: {len(summary)}")
        assert len(summary) > 0, "Expected non-empty market summary"

        print("\n5. Testing live market...")
        live = await client.get_live_market()
        print(f"   [OK] Live market: {len(live)} symbols (0 when market is closed)")

        print("\n6. Testing today's prices...")
        prices = await client.get_today_prices(page=0, size=10)
        items = prices.get("content", [])
        print(f"   [OK] Today's prices sample: {len(items)} items (total={prices.get('totalElements')})")
        assert len(items) > 0, "Expected non-empty today's prices"

        print("\n7. Testing floor sheet...")
        fs = await client.get_floor_sheet(page=0, size=10)
        fs_items = fs.get("floorsheets", {}).get("content", [])
        print(f"   [OK] Floor sheet sample: {len(fs_items)} entries")
        assert len(fs_items) > 0, "Expected non-empty floor sheet"

        print("\n8. Testing top gainers & sector summary...")
        gainers = await client.get_top_gainers(all_symbols=False)
        sectors = await client.get_sector_summary()
        print(f"   [OK] Top gainers: {len(gainers)}, Sectors: {len(sectors)}")
        assert len(gainers) > 0 and len(sectors) > 0

        print("\n9. Testing company list...")
        companies = await client.get_company_list()
        print(f"   [OK] Companies: {len(companies)}")
        assert len(companies) > 0

        print("\n10. Testing historical data (NABIL)...")
        hist = await client.get_historical_data("NABIL")
        print(f"   [OK] Historical records for NABIL: {len(hist)}")
        assert len(hist) > 0

        print("\n[DONE] All tests passed!")


if __name__ == "__main__":
    asyncio.run(test_client())
