#!/usr/bin/env python3
"""Test script to verify NEPSE client works"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from nepse.client import NepseClient


async def test_client():
    """Test basic client functionality"""
    print("Testing NEPSE Client...")
    
    async with NepseClient() as client:
        # Test authentication
        print("\n1. Testing authentication...")
        try:
            # This will trigger authentication via prove endpoint
            await client._refresh_token()
            print(f"   [OK] Authenticated successfully")
            print(f"   Token: {client._tokens.access_token[:50]}...")
        except Exception as e:
            print(f"   [FAIL] Authentication failed: {e}")
            return
        
        # Test market open status
        print("\n2. Testing market open status...")
        try:
            status = await client.get_market_open_status()
            print(f"   [OK] Market status: {status}")
        except Exception as e:
            print(f"   [FAIL] Market status failed: {e}")
        
        # Test NEPSE index
        print("\n3. Testing NEPSE index...")
        try:
            index = await client.get_nepse_index()
            print(f"   [OK] Index: {index}")
        except Exception as e:
            print(f"   [FAIL] Index failed: {e}")
        
        # Test market summary
        print("\n4. Testing market summary...")
        try:
            summary = await client.get_market_summary()
            print(f"   [OK] Summary: {summary}")
        except Exception as e:
            print(f"   [FAIL] Summary failed: {e}")
        
        # Test live market (small sample)
        print("\n5. Testing live market...")
        try:
            live = await client.get_live_market()
            print(f"   [OK] Live market: {len(live)} symbols")
            if live:
                print(f"   Sample: {live[0]}")
        except Exception as e:
            print(f"   [FAIL] Live market failed: {e}")
        
        # Test top gainers
        print("\n6. Testing top gainers...")
        try:
            gainers = await client.get_top_gainers()
            print(f"   [OK] Top gainers: {len(gainers)}")
            if gainers:
                print(f"   Top: {gainers[0]}")
        except Exception as e:
            print(f"   [FAIL] Top gainers failed: {e}")
        
        # Test company list
        print("\n7. Testing company list...")
        try:
            companies = await client.get_company_list()
            print(f"   [OK] Companies: {len(companies)}")
            if companies:
                print(f"   Sample: {companies[0]}")
        except Exception as e:
            print(f"   [FAIL] Company list failed: {e}")
        
        print("\n[DONE] All tests completed!")


if __name__ == "__main__":
    asyncio.run(test_client())