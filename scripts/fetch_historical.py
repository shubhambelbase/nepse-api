#!/usr/bin/env python3
"""Fetch historical OHLCV data - for GitHub Actions (post-market)"""

import asyncio
import sys
from datetime import date, timedelta

sys.path.insert(0, 'src')

from nepse.client import NepseClient
from nepse.storage import CSVStorage
from nepse.models import HistoricalData


async def main():
    today = date.today().isoformat()
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    storage = CSVStorage('data')
    
    async with NepseClient() as client:
        # Get company list
        companies_df = storage.get_company_list()
        if companies_df.empty:
            print("No company list available")
            return
        
        symbols = companies_df['symbol'].tolist()
        print(f"Fetching historical data for {len(symbols)} symbols...")
        
        for symbol in symbols[:100]:  # Limit to avoid timeout
            try:
                hist = await client.get_historical_data(symbol, yesterday, today)
                if hist:
                    h_list = [HistoricalData(
                        symbol=symbol,
                        date=h.get('date') or h.get('timestamp'),
                        open=h.get('open'),
                        high=h.get('high'),
                        low=h.get('low'),
                        close=h.get('close') or h.get('ltp'),
                        volume=h.get('volume'),
                        turnover=h.get('turnover'),
                        trades=h.get('trades'),
                    ) for h in hist]
                    if h_list:
                        storage.save_historical_data(symbol, h_list)
                        print(f"  Saved {len(h_list)} records for {symbol}")
            except Exception as e:
                print(f"  Error for {symbol}: {e}")
                continue
    
    print("Historical fetch done!")


if __name__ == "__main__":
    asyncio.run(main())