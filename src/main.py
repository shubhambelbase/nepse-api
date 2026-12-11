#!/usr/bin/env python3
"""
NEPSE API Data Fetcher

Main entry point for fetching and storing NEPSE data.
Can be run manually or via GitHub Actions.
"""

import argparse
import asyncio
import logging
import sys
from datetime import date
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from nepse.client import NepseClient
from nepse.storage import CSVStorage
from nepse.models import (
    LiveQuote, MarketSummary, NepseIndex, FloorSheetEntry,
    Company, TopGainerLoser, HistoricalData, SectorSummary
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def fetch_all_data(storage: CSVStorage, client: NepseClient, today: str):
    """Fetch all available data"""
    
    # 1. Live market snapshot
    logger.info("Fetching live market...")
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
                    logger.debug(f"Error parsing quote: {e}")
            
            if quotes:
                storage.save_live_quotes(quotes, today)
                logger.info(f"Saved {len(quotes)} live quotes")
    except Exception as e:
        logger.error(f"Error fetching live market: {e}")
    
    # 2. Market summary
    logger.info("Fetching market summary...")
    try:
        summary_data = await client.get_market_summary()
        if summary_data:
            storage.save_market_summary(MarketSummary(
                total_turnover=summary_data.get('totalTurnover') or summary_data.get('turnover'),
                total_trades=summary_data.get('totalTrades') or summary_data.get('trades'),
                total_volume=summary_data.get('totalVolume') or summary_data.get('volume'),
                market_status='OPEN',
            ), today)
            logger.info("Saved market summary")
    except Exception as e:
        logger.error(f"Error fetching market summary: {e}")
    
    # 3. NEPSE Index
    logger.info("Fetching NEPSE index...")
    try:
        index_data = await client.get_nepse_index()
        if index_data:
            storage.save_nepse_index(NepseIndex(
                index_value=index_data.get('index') or index_data.get('value') or index_data.get('close'),
                change=index_data.get('change'),
                percent_change=index_data.get('percentChange') or index_data.get('pctChange'),
            ), today)
            logger.info("Saved NEPSE index")
    except Exception as e:
        logger.error(f"Error fetching index: {e}")
    
    # 4. Today's prices
    logger.info("Fetching today's prices...")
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
            logger.info(f"Saved {len(all_prices)} today prices")
    except Exception as e:
        logger.error(f"Error fetching today prices: {e}")
    
    # 5. Top lists
    logger.info("Fetching top lists...")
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
            logger.info(f"Saved {len(g_list)} top gainers")
        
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
            logger.info(f"Saved {len(l_list)} top losers")
        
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
            logger.info(f"Saved {len(t_list)} top turnover")
    except Exception as e:
        logger.error(f"Error fetching top lists: {e}")
    
    # 6. Floor sheet
    logger.info("Fetching floor sheet...")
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
                logger.info(f"Saved {len(entries)} floor sheet entries")
    except Exception as e:
        logger.error(f"Error fetching floor sheet: {e}")
    
    # 7. Company list
    logger.info("Fetching company list...")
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
                logger.info(f"Saved {len(c_list)} companies")
    except Exception as e:
        logger.error(f"Error fetching company list: {e}")
    
    # 8. Sector summary
    logger.info("Fetching sector summary...")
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
            logger.info(f"Saved {len(s_list)} sector summaries")
    except Exception as e:
        logger.error(f"Error fetching sector summary: {e}")


async def fetch_historical_data(storage: CSVStorage, client: NepseClient, target_date: str):
    """Fetch historical OHLCV data for all symbols"""
    from datetime import timedelta
    
    logger.info("Fetching historical data...")
    companies_df = storage.get_company_list()
    if companies_df.empty:
        logger.warning("No company list available")
        return
    
    symbols = companies_df['symbol'].tolist()
    logger.info(f"Fetching historical data for {len(symbols)} symbols...")
    
    for symbol in symbols[:100]:  # Limit to avoid timeout
        try:
            hist = await client.get_historical_data(symbol, target_date, target_date)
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
                    logger.info(f"  Saved {len(h_list)} records for {symbol}")
        except Exception as e:
            logger.debug(f"  Error for {symbol}: {e}")
            continue


def create_api_index(data_path: Path):
    """Create index.json for GitHub Pages"""
    import json
    from datetime import datetime
    
    index = {
        'name': 'NEPSE API',
        'description': 'Nepal Stock Exchange data API',
        'updated': datetime.utcnow().isoformat() + 'Z',
        'endpoints': {
            'live_quotes': 'data/live/YYYY-MM-DD_live_quotes.csv',
            'market_summary': 'data/live/YYYY-MM-DD_market_summary.csv',
            'nepse_index': 'data/live/YYYY-MM-DD_nepse_index.csv',
            'today_prices': 'data/live/YYYY-MM-DD_today_prices.csv',
            'floor_sheet': 'data/floorsheet/YYYY-MM-DD_floorsheet.csv',
            'top_gainers': 'data/summary/YYYY-MM-DD_top_gainers.csv',
            'top_losers': 'data/summary/YYYY-MM-DD_top_losers.csv',
            'top_turnover': 'data/summary/YYYY-MM-DD_top_turnover.csv',
            'companies': 'data/company/companies.csv',
            'sectors': 'data/summary/YYYY-MM-DD_sector_summary.csv',
            'historical': 'data/historical/SYMBOL_historical.csv',
            'indices': 'data/indices/INDEX_history.csv',
            'market_depth': 'data/market-depth/SYMBOL_YYYY-MM-DD_depth.csv',
        },
        'raw_csv_base': f'https://raw.githubusercontent.com/{{owner}}/{{repo}}/main/data/',
    }
    
    (data_path / "index.json").write_text(json.dumps(index, indent=2))
    logger.info("Created API index.json")


async def main():
    parser = argparse.ArgumentParser(description="Fetch NEPSE data")
    parser.add_argument("--historical", action="store_true", help="Also fetch historical data")
    parser.add_argument("--date", type=str, help="Target date (YYYY-MM-DD), defaults to today")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--username", type=str, help="NEPSE username (or set NEPSE_USERNAME env)")
    parser.add_argument("--password", type=str, help="NEPSE password (or set NEPSE_PASSWORD env)")
    args = parser.parse_args()
    
    today = args.date or date.today().isoformat()
    data_path = Path(args.data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    storage = CSVStorage(data_path)
    
    async with NepseClient(username=args.username, password=args.password) as client:
        await fetch_all_data(storage, client, today)
        
        if args.historical:
            await fetch_historical_data(storage, client, today)
    
    create_api_index(data_path)
    logger.info("Done!")


if __name__ == "__main__":
    asyncio.run(main())