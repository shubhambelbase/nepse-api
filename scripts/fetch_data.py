#!/usr/bin/env python3
"""Fetch all NEPSE data - for GitHub Actions"""

import asyncio
import sys
from datetime import date

sys.path.insert(0, 'src')

from nepse.client import NepseClient
from nepse.storage import CSVStorage
from nepse.models import (
    LiveQuote, MarketSummary, NepseIndex, FloorSheetEntry,
    Company, TopGainerLoser, HistoricalData, SectorSummary
)


async def fetch_all(storage: CSVStorage, client: NepseClient, today: str):
    """Fetch all available data"""
    
    # 1. Live market snapshot
    print("Fetching live market...")
    try:
        live_data = await client.get_live_market()
        if live_data:
            quotes = []
            for item in live_data:
                try:
                    quotes.append(LiveQuote(
                        symbol=item.get('symbol', ''),
                        ltp=item.get('ltp'),
                        change=item.get('change'),
                        percent_change=item.get('percentChange') or item.get('pctChange'),
                        open=item.get('openPrice') or item.get('open'),
                        high=item.get('highPrice') or item.get('high'),
                        low=item.get('lowPrice') or item.get('low'),
                        volume=item.get('volume') or item.get('totalTradedQuantity'),
                        turnover=item.get('turnover') or item.get('totalTradeAmount'),
                        prev_close=item.get('previousClose') or item.get('prevClose'),
                        trade_count=item.get('totalTrades') or item.get('tradeCount'),
                    ))
                except Exception as e:
                    print(f"Error parsing quote: {e}")
            
            if quotes:
                storage.save_live_quotes(quotes, today)
                print(f"Saved {len(quotes)} live quotes")
    except Exception as e:
        print(f"Error fetching live market: {e}")
    
    # 2. Market summary
    print("Fetching market summary...")
    try:
        summary_data = await client.get_market_summary()
        if summary_data:
            storage.save_market_summary(MarketSummary(
                total_turnover=summary_data.get('totalTurnover') or summary_data.get('turnover'),
                total_trades=summary_data.get('totalTrades') or summary_data.get('trades'),
                total_volume=summary_data.get('totalVolume') or summary_data.get('volume'),
                market_status='OPEN',
            ), today)
            print("Saved market summary")
    except Exception as e:
        print(f"Error fetching market summary: {e}")
    
    # 3. NEPSE Index
    print("Fetching NEPSE index...")
    try:
        index_data = await client.get_nepse_index()
        if index_data:
            storage.save_nepse_index(NepseIndex(
                index_value=index_data.get('index') or index_data.get('value') or index_data.get('close'),
                change=index_data.get('change'),
                percent_change=index_data.get('percentChange') or index_data.get('pctChange'),
            ), today)
            print("Saved NEPSE index")
    except Exception as e:
        print(f"Error fetching index: {e}")
    
    # 4. Today's prices
    print("Fetching today's prices...")
    try:
        page = 1
        all_prices = []
        while True:
            price_data = await client.get_today_prices(page=page, size=500)
            if not price_data or not price_data.get('items'):
                break
            items = price_data.get('items', [])
            if not items:
                break
            for item in items:
                try:
                    all_prices.append(LiveQuote(
                        symbol=item.get('symbol', ''),
                        ltp=item.get('ltp') or item.get('closePrice'),
                        change=item.get('change'),
                        percent_change=item.get('percentChange'),
                        open=item.get('openPrice'),
                        high=item.get('highPrice'),
                        low=item.get('lowPrice'),
                        volume=item.get('volume') or item.get('totalTradedQuantity'),
                        turnover=item.get('turnover') or item.get('totalTradeAmount'),
                        prev_close=item.get('previousClose'),
                    ))
                except Exception as e:
                    pass
            if len(items) < 500:
                break
            page += 1
        
        if all_prices:
            storage.save_today_prices(all_prices, today)
            print(f"Saved {len(all_prices)} today prices")
    except Exception as e:
        print(f"Error fetching today prices: {e}")
    
    # 5. Top lists
    print("Fetching top lists...")
    try:
        gainers = await client.get_top_gainers()
        if gainers:
            g_list = [TopGainerLoser(
                symbol=g.get('symbol', ''),
                ltp=g.get('ltp'),
                change=g.get('change'),
                percent_change=g.get('percentChange'),
                volume=g.get('volume'),
                turnover=g.get('turnover'),
            ) for g in gainers]
            storage.save_top_gainers(g_list, today)
            print(f"Saved {len(g_list)} top gainers")
        
        losers = await client.get_top_losers()
        if losers:
            l_list = [TopGainerLoser(
                symbol=l.get('symbol', ''),
                ltp=l.get('ltp'),
                change=l.get('change'),
                percent_change=l.get('percentChange'),
                volume=l.get('volume'),
                turnover=l.get('turnover'),
            ) for l in losers]
            storage.save_top_losers(l_list, today)
            print(f"Saved {len(l_list)} top losers")
        
        turnover = await client.get_top_turnover()
        if turnover:
            t_list = [TopGainerLoser(
                symbol=t.get('symbol', ''),
                ltp=t.get('ltp'),
                change=t.get('change'),
                percent_change=t.get('percentChange'),
                volume=t.get('volume'),
                turnover=t.get('turnover'),
            ) for t in turnover]
            storage.save_top_turnover(t_list, today)
            print(f"Saved {len(t_list)} top turnover")
    except Exception as e:
        print(f"Error fetching top lists: {e}")
    
    # 6. Floor sheet
    print("Fetching floor sheet...")
    try:
        fs_data = await client.get_floor_sheet(page=1, size=500)
        if fs_data and fs_data.get('items'):
            entries = []
            for item in fs_data.get('items', []):
                try:
                    entries.append(FloorSheetEntry(
                        contract_id=item.get('contractId'),
                        symbol=item.get('symbol', ''),
                        buyer_broker=item.get('buyerBroker') or item.get('buyer'),
                        seller_broker=item.get('sellerBroker') or item.get('seller'),
                        quantity=item.get('quantity') or item.get('qty'),
                        rate=item.get('rate') or item.get('price'),
                        amount=item.get('amount') or item.get('value'),
                    ))
                except Exception as e:
                    pass
            if entries:
                storage.save_floor_sheet(entries, today)
                print(f"Saved {len(entries)} floor sheet entries")
    except Exception as e:
        print(f"Error fetching floor sheet: {e}")
    
    # 7. Company list
    print("Fetching company list...")
    try:
        companies = await client.get_company_list()
        if companies:
            c_list = []
            for c in companies:
                try:
                    c_list.append(Company(
                        symbol=c.get('symbol', ''),
                        company_name=c.get('companyName') or c.get('name'),
                        sector=c.get('sectorName') or c.get('sector'),
                        listing_date=c.get('listingDate'),
                        paid_up_value=c.get('paidUpValue'),
                        market_price=c.get('marketPrice'),
                        total_shares=c.get('totalShares') or c.get('issuedShares'),
                        public_shares=c.get('publicShares'),
                        promoter_shares=c.get('promoterShares'),
                        eps=c.get('eps'),
                        pe_ratio=c.get('peRatio'),
                        book_value=c.get('bookValue'),
                    ))
                except Exception as e:
                    pass
            if c_list:
                storage.save_company_list(c_list)
                print(f"Saved {len(c_list)} companies")
    except Exception as e:
        print(f"Error fetching company list: {e}")
    
    # 8. Sector summary
    print("Fetching sector summary...")
    try:
        sectors = await client.get_sector_summary()
        if sectors:
            s_list = [SectorSummary(
                sector_name=s.get('sectorName') or s.get('name', ''),
                total_turnover=s.get('totalTurnover') or s.get('turnover'),
                total_volume=s.get('totalVolume') or s.get('volume'),
                total_trades=s.get('totalTrades') or s.get('trades'),
                company_count=s.get('companyCount'),
                top_gainer=s.get('topGainer'),
                top_loser=s.get('topLoser'),
            ) for s in sectors]
            storage.save_sector_summary(s_list, today)
            print(f"Saved {len(s_list)} sector summaries")
    except Exception as e:
        print(f"Error fetching sector summary: {e}")


async def main():
    today = date.today().isoformat()
    storage = CSVStorage('data')
    
    async with NepseClient() as client:
        await fetch_all(storage, client, today)
    
    print("Done!")


if __name__ == "__main__":
    asyncio.run(main())