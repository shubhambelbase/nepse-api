# AGENT_CONTEXT.md — NEPSE API

Last updated: 2026-12-18
Status: Working locally and verified on GitHub Actions; `data/latest/` snapshots, enriched `market_summary`/`companies`/`top_*`/`sector_summary`, `daily_summary.md` report, updated `README.md`, and upgraded GitHub Pages portal ready.

## Project Overview
Unofficial Nepal Stock Exchange (NEPSE) market data collector. Uses async Python (`httpx` + `pydantic` + `pandas`) to fetch public market feeds from `https://nepalstock.com/api`, saves organized CSVs under `data/` (including date-free snapshots in `data/latest/`), and automates collection + GitHub Pages publishing via GitHub Actions.

## Stack & Versions
- Python 3.11+ (CI uses 3.11; local tested on Python 3.14)
- `httpx>=0.27.0`, `pydantic>=2.7.0`, `pandas>=2.2.0`, `python-dotenv>=1.0.0`
- GitHub Actions (`ubuntu-latest`) + GitHub Pages

## Repo Layout
- `src/nepse/client.py` — `NepseClient` async API client, `css.wasm`-equivalent Salter JWE token cleaning (`_clean_token`), dynamic POST `{"id": ...}` computation (`_compute_post_id`), Nepal Time (`NPT_TZ = UTC+5:45`) helpers.
- `src/nepse/models.py` — Pydantic models (`LiveQuote`, `MarketSummary`, `NepseIndex`, `FloorSheetEntry`, `Company`, `MarketDepth`, `TopGainerLoser`, `HistoricalData`, `IndexHistory`, `SectorSummary`, `Member`).
- `src/nepse/storage.py` — `CSVStorage` for reading/writing dated CSVs (`live/`, `floorsheet/`, `summary/`, `company/`, `historical/`, `indices/`, `market-depth/`) and date-free snapshots in `data/latest/`.
- `src/main.py` — Shared `fetch_all_data`, `fetch_historical_data`, `create_api_index` + CLI entry point.
- `scripts/check_market.py` — Checks `/api/nots/nepse-data/market-open` and writes `market_status.txt` (`true`/`false`).
- `scripts/fetch_data.py` — CI wrapper calling `fetch_all_data` (exits `1` if zero datasets save).
- `scripts/fetch_historical.py` — CI post-market wrapper calling `fetch_historical_data`.
- `scripts/create_index.py` — Generates `data/index.json`.
- `.github/workflows/fetch-data.yml` — Scheduled (`*/15 5-9 * * 0-4` and `30 9 * * 0-4` UTC) fetch & commit workflow.
- `.github/workflows/pages.yml` — Builds `data/index.html` and deploys `data/` to GitHub Pages.
- `README.md` — Repo homepage with one-click links to `data/latest/` and GitHub Pages.
- `test_client.py` — End-to-end live API verification script.

## Install / Run / Test
```bash
pip install -r requirements.txt
python test_client.py
python src/main.py --historical
```

## Key Conventions & NEPSE Quirks
- All dates and default timestamps use Nepal Time (`UTC+5:45`).
- NEPSE returns HTTP `200` with `0` bytes (not `401`) when a `Salter` token or POST `id` is rejected; `NepseClient._request` treats empty auth responses as auth failures and refreshes/retries.
- `lives-market` legitimately returns `[]` (2 bytes) when the market is closed.
- Pagination on Spring Boot endpoints (`today-price`, `floorsheet`) is 0-indexed (`page=0`).
- `market-open` returns `{"isOpen": "OPEN"|"CLOSE"|"HALT", "id": <int>, ...}`.
