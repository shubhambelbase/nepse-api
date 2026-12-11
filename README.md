# NEPSE API 📈

Unofficial Nepal Stock Exchange (NEPSE) data API with automated daily collection via GitHub Actions.

---

## ⚖️ LEGAL DISCLAIMER — READ BEFORE USE

**This project is for educational and research purposes only.**

- **Not affiliated** with Nepal Stock Exchange (NEPSE), Securities Board of Nepal (SEBON), or any government entity
- **No unauthorized access** — Uses only publicly accessible API endpoints that return data without authentication barriers
- **Respectful scraping** — Rate-limited (15 min intervals), runs only during market hours (11:00-15:00 NPT), exponential backoff
- **No warranty** — Data may be delayed, incomplete, or inaccurate. **Do not use for trading decisions.**
- **Compliance** — If NEPSE/SEBON requests removal, this repo will be taken down immediately
- **Your responsibility** — Check Nepal's prevailing laws (Electronic Transactions Act 2063, Securities Act 2063, etc.) before deploying

**By using this code, you agree to:**
1. Not use for commercial purposes without NEPSE's written permission
2. Not overload their servers (built-in 15-min delays enforce this)
3. Accept full liability for any legal consequences
4. Remove/deploy at your own risk

---

## Features

## Features

- **Live Market Data**: Real-time quotes, market summary, NEPSE index
- **Floor Sheet**: Trade-by-trade data (buyer/seller broker, quantity, price)
- **Today's Prices**: End-of-day prices for all symbols
- **Top Lists**: Gainers, losers, turnover, trades
- **Company Directory**: Complete listed company information
- **Historical OHLCV**: Daily candles for all symbols
- **Sector Summaries**: Sector-wise performance
- **Market Depth**: Order book data (when available)

## Data Sources

- Primary: Official [nepalstock.com](https://nepalstock.com) API (Salter JWE authentication)
- Automatic token refresh with salt-based JWE cleaning
- Respectful scraping with rate limiting and retry logic

## Quick Start

### 1. Local Development

```bash
cd nepse-api
pip install -r requirements.txt

# Set credentials (optional - works without for public data)
export NEPSE_USERNAME="your_username"
export NEPSE_PASSWORD="your_password"

# Fetch today's data
python src/main.py

# Fetch with historical data
python src/main.py --historical
```

### 2. GitHub Actions (Automated)

1. Fork this repo
2. Add secrets in Settings → Secrets → Actions:
   - `NEPSE_USERNAME` (optional)
   - `NEPSE_PASSWORD` (optional)
3. Enable GitHub Pages: Settings → Pages → Source: "GitHub Actions"
4. Data updates automatically:
   - **Every 15 min during market hours** (11:00-15:00 NPT)
   - **Once after market close** (15:15 NPT) for final data + historical

### 3. Access Data

**GitHub Pages (static JSON/CSV):**
```
https://YOUR_USERNAME.github.io/nepse-api/
```

**Raw CSV files:**
```
https://raw.githubusercontent.com/YOUR_USERNAME/nepse-api/main/data/live/2024-01-15_live_quotes.csv
```

**API Index:**
```
https://YOUR_USERNAME.github.io/nepse-api/data/index.json
```

## Data Structure

```
data/
├── index.json                    # API index
├── live/
│   ├── YYYY-MM-DD_live_quotes.csv      # Real-time quotes
│   ├── YYYY-MM-DD_market_summary.csv   # Turnover, trades, volume
│   ├── YYYY-MM-DD_nepse_index.csv      # NEPSE index
│   └── YYYY-MM-DD_today_prices.csv     # End-of-day prices
├── historical/
│   └── SYMBOL_historical.csv           # OHLCV history
├── indices/
│   ├── YYYY-MM-DD_indices.csv          # Daily index snapshot
│   └── INDEX_history.csv               # Index history
├── floorsheet/
│   └── YYYY-MM-DD_floorsheet.csv       # Trade log
├── company/
│   ├── companies.csv                   # Master company list
│   ├── members.csv                     # Broker list
│   └── company_details_SYMBOL.csv      # Detailed info
├── market-depth/
│   └── SYMBOL_YYYY-MM-DD_depth.csv     # Order book
└── summary/
    ├── YYYY-MM-DD_top_gainers.csv
    ├── YYYY-MM-DD_top_losers.csv
    ├── YYYY-MM-DD_top_turnover.csv
    └── YYYY-MM-DD_sector_summary.csv
```

## CSV Schema Examples

### Live Quotes (`live_quotes.csv`)
```csv
symbol,ltp,change,percent_change,open,high,low,volume,turnover,prev_close,trade_count,timestamp
NABIL,850.0,5.0,0.59,845.0,855.0,840.0,12500,10625000,845.0,342,2024-01-15T11:30:00
```

### Floor Sheet (`floorsheet.csv`)
```csv
contract_id,symbol,buyer_broker,seller_broker,quantity,rate,amount,trade_date,timestamp
123456,NABIL,Broker A,Broker B,100,850.0,85000,2024-01-15,2024-01-15T11:30:00
```

### Company List (`companies.csv`)
```csv
symbol,company_name,sector,listing_date,paid_up_value,market_price,total_shares,public_shares,promoter_shares,eps,pe_ratio,book_value,timestamp
NABIL,"Nabil Bank Limited","Commercial Banks",2005-07-12,100.0,850.0,100000000,30000000,70000000,25.5,33.3,180.0,2024-01-15T11:30:00
```

## Using the Data

### Python (pandas)
```python
import pandas as pd

# Live quotes
df = pd.read_csv("https://raw.githubusercontent.com/USER/nepse-api/main/data/live/2024-01-15_live_quotes.csv")

# Historical data for NABIL
hist = pd.read_csv("https://raw.githubusercontent.com/USER/nepse-api/main/data/historical/NABIL_historical.csv")

# Company master list
companies = pd.read_csv("https://raw.githubusercontent.com/USER/nepse-api/main/data/company/companies.csv")
```

### JavaScript (fetch)
```javascript
const response = await fetch('https://USER.github.io/nepse-api/data/live/2024-01-15_live_quotes.csv');
const text = await response.text();
// Parse CSV with PapaParse or similar
```

## API Endpoints Summary

| Category | Endpoint | Frequency |
|----------|----------|-----------|
| Live Quotes | `/api/nots/lives-market` | 15 min (market hours) |
| NEPSE Index | `/api/nots/nepse-index` | 15 min |
| Market Summary | `/api/nots/market-summary/` | 15 min |
| Today's Prices | `/api/nots/nepse-data/today-price` | 15 min |
| Floor Sheet | `/api/nots/nepse-data/floorsheet` | 15 min |
| Top Gainers | `/api/nots/top-ten/top-gainer` | 15 min |
| Top Losers | `/api/nots/top-ten/top-loser` | 15 min |
| Top Turnover | `/api/nots/top-ten/turnover` | 15 min |
| Company List | `/api/nots/company/list` | Daily |
| Historical | `/api/nots/market/graphdata/daily/` | Post-market |
| Sector Summary | `/api/nots/sector-summary` | 15 min |

## Authentication

The API uses **Salter JWE** authentication:
1. Call `/api/authenticate/prove` → returns JWE token + 5 salts
2. Clean token by removing 5 salt-derived junk characters
3. Use `Authorization: Salter <cleaned_token>` header
4. Token auto-refreshed on 401

## Rate Limits & Ethics

- **Respectful delays**: Built-in exponential backoff
- **Trading hours only**: No unnecessary load outside 11:00-15:00 NPT
- **Caching**: GitHub Actions caches pip dependencies
- **No warranty**: Unofficial, use at your own risk

## License

MIT License - Data belongs to NEPSE/Nepal Stock Exchange.

## Disclaimer

This is an unofficial API wrapper. Not affiliated with Nepal Stock Exchange. 
Data accuracy not guaranteed. Check official NEPSE sources for trading decisions.