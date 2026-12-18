# NEPSE API

Unofficial Nepal Stock Exchange (NEPSE) data API with automated daily collection via GitHub Actions, AI market signals, and a live web dashboard.

**Live AI Dashboard:** [https://shubhambelbase.github.io/nepse-api/](https://shubhambelbase.github.io/nepse-api/) · **Accuracy Tracker:** [https://shubhambelbase.github.io/nepse-api/accuracy.html](https://shubhambelbase.github.io/nepse-api/accuracy.html)

---

## Latest Market Data (One-Click Access)

Open the [latest snapshot folder](data/latest) or click any file below to browse formatted tables right on GitHub:

| Dataset | View on GitHub | What's Inside |
|---------|----------------|---------------|
| AI Market Signals | [Open Report](data/latest/ai_signals.md) | Daily trend scores, unusual volume alerts, broker flow, and groups |
| Daily Market Report | [Open Report](data/latest/daily_summary.md) | Formatted post-market summary, indices, movers, and sectors |
| Today's Prices | [Open Table](data/latest/today_prices.csv) | Daily open, high, low, close, volume, and turnover |
| NEPSE Indices | [Open Table](data/latest/nepse_index.csv) | NEPSE, Sensitive, Float, and Sensitive Float indices |
| Market Summary | [Open Table](data/latest/market_summary.csv) | Total turnover, shares traded, transactions, and status |
| Floor Sheet | [Open Table](data/latest/floorsheet.csv) | Trade-by-trade log with buyer and seller brokers |
| Listed Companies | [Open Table](data/company/companies.csv) | Company directory, sectors, status, and latest price |
| Top Gainers | [Open Table](data/latest/top_gainers.csv) | Highest percentage gainers with volume and turnover |
| Top Losers | [Open Table](data/latest/top_losers.csv) | Biggest decliners with volume and turnover |
| Top Turnover | [Open Table](data/latest/top_turnover.csv) | Highest turnover stocks with price change and volume |
| Sector Summary | [Open Table](data/latest/sector_summary.csv) | Sector turnover, company count, top gainer, and loser |
| API Index | [Open JSON](data/index.json) | Machine-readable JSON index of all endpoints |

**GitHub Pages Portal (Direct CSV Downloads):** [https://shubhambelbase.github.io/nepse-api/](https://shubhambelbase.github.io/nepse-api/)

---

## Legal Disclaimer

**This project is for educational and research purposes only.**

- **Not affiliated** with Nepal Stock Exchange (NEPSE), Securities Board of Nepal (SEBON), or any government entity
- **Public endpoints only**: Uses publicly accessible NEPSE web API endpoints
- **Respectful collection**: Scheduled during market hours (11:00-15:00 NPT, Sun-Thu) with retry backoff
- **No warranty**: Data may be delayed, incomplete, or inaccurate. **Do not use for trading decisions.**
- **Compliance**: If NEPSE/SEBON requests removal, this repository will be taken down immediately
- **Your responsibility**: Check Nepal's prevailing laws (Electronic Transactions Act 2063, Securities Act 2063, etc.) before deploying

---

## Features

- **Latest Snapshots**: Date-free CSV files in the `latest` folder always holding the newest snapshot
- **Live Market Data**: Intraday quotes (during market hours), market summary, NEPSE indices, and end-of-day prices
- **Floor Sheet**: Trade-by-trade log (buyer/seller broker, quantity, rate, amount)
- **Top Lists**: Top gainers, top losers, and top turnover stocks enriched with volume and price change
- **Company Directory**: Complete listed company directory with sector, status, instrument type, and market price
- **Historical OHLCV**: Daily candles for listed symbols (post-market)
- **Sector Summaries**: Sector-wise turnover, volume, trades, company count, top gainer, and top loser

## Folder Layout

- `latest`: Date-free snapshots updated on every run inside `data`
- `live`: Dated intraday and end-of-day snapshots (`YYYY-MM-DD_*`)
- `floorsheet`: Daily trade logs (`YYYY-MM-DD_floorsheet.csv`)
- `company`: Master company directory (`companies.csv`)
- `summary`: Daily top lists and sector summaries
- `historical`: Per-symbol OHLCV candle history (`SYMBOL_historical.csv`)
- `index.json`: JSON endpoint directory

## CSV Columns Reference

- **Companies (`companies.csv`)**: `security_id`, `symbol`, `company_name`, `sector`, `status` (`A` active, `D` delisted, `S` suspended), `instrument_type`, `market_price`, `website`, `email`, `regulatory_body`, `timestamp`.
- **Today's Prices (`today_prices.csv`)**: `symbol`, `ltp`, `change`, `percent_change`, `open`, `high`, `low`, `volume`, `turnover`, `prev_close`, `trade_count`, `timestamp`.
- **Floor Sheet (`floorsheet.csv`)**: `contract_id`, `symbol`, `buyer_broker`, `seller_broker`, `quantity`, `rate`, `amount`, `trade_date`, `timestamp`.

## Using the Data

Load latest prices, company directory, or symbol history directly in Python or JavaScript:

```python
import pandas as pd

prices = pd.read_csv(
    "https://shubhambelbase.github.io/nepse-api/latest/today_prices.csv"
)
companies = pd.read_csv(
    "https://raw.githubusercontent.com/shubhambelbase/nepse-api/main/data/company/companies.csv"
)
hist = pd.read_csv(
    "https://raw.githubusercontent.com/shubhambelbase/nepse-api/main/data/historical/NABIL_historical.csv"
)
```

```javascript
const response = await fetch(
  "https://shubhambelbase.github.io/nepse-api/latest/today_prices.csv"
);
const csvText = await response.text();
```

## Local Development

Install dependencies, verify endpoints, and run a local fetch:

```bash
pip install -r requirements.txt
python test_client.py
python src/main.py
python src/main.py --historical
```

## Automated Schedule (GitHub Actions)

- **Market hours:** Every 15 minutes (`*/15 5-9 * * 0-4` UTC / 11:00-15:00 NPT, Sun-Thu)
- **Post-market:** `09:30 UTC` (`15:15 NPT`, Sun-Thu) for final closing data and historical OHLCV
- **GitHub Pages:** Automatically deploys `data/` whenever data files update

## License

MIT License. Market data belongs to Nepal Stock Exchange (NEPSE).
