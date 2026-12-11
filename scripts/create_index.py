#!/usr/bin/env python3
"""Create API index.json for GitHub Pages"""

import json
from datetime import datetime
from pathlib import Path


def main():
    data_path = Path('data')
    data_path.mkdir(parents=True, exist_ok=True)
    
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
        'raw_csv_base': 'https://raw.githubusercontent.com/{owner}/{repo}/main/data/',
    }
    
    (data_path / "index.json").write_text(json.dumps(index, indent=2))
    print("Created API index.json")


if __name__ == "__main__":
    main()