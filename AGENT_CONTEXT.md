# AGENT_CONTEXT.md — NEPSE API

Last updated: 2026-12-19 (added 9-page Quant Strategy paper-trading wallet at `web/quant.html`)
Status: Working locally and on GitHub Actions; all 5 AI models (Models 1–4 + Master Ensemble) trained on 2011–2026 data (`models/nepse_models.joblib`, ~1 MB), daily signals + accuracy tracking + real-life NEPSE T+2 paper trading (`web/paper-trade.html`) live in CI and GitHub Pages.

## Project Overview
Unofficial Nepal Stock Exchange (NEPSE) market data collector and ML signal generator. Uses async Python (`httpx` + `pydantic` + `pandas`) to fetch public market feeds from `https://nepalstock.com/api`, saves organized CSVs and Markdown reports under `data/` (including date-free `data/latest/`), trains 4 `scikit-learn` models locally, and runs daily predictions in GitHub Actions.

## Stack & Versions
- Python 3.11+ (CI uses 3.11; local tested on Python 3.14)
- `httpx>=0.27.0`, `pydantic>=2.7.0`, `pandas>=2.2.0`, `python-dotenv>=1.0.0`, `scikit-learn>=1.5.0`, `joblib>=1.3.0`
- GitHub Actions (`ubuntu-latest`) + GitHub Pages

## Repo Layout
- `src/nepse/client.py` — `NepseClient` async API client, `css.wasm`-equivalent Salter JWE cleaning (`_clean_token`), dynamic POST `{"id": ...}` (`_compute_post_id`), Nepal Time (`NPT_TZ = UTC+5:45`).
- `src/nepse/models.py` & `src/nepse/storage.py` — Pydantic models and CSV/Markdown storage (`data/latest/`, dated archives).
- `src/main.py` — Shared `fetch_all_data`, `fetch_historical_data`, `create_api_index` + CLI entry point.
- `src/ml/features.py` — Historical loader (`.tmp/nepse-open-data` + `.tmp/cache/`) and leak-free price, volume, index, and broker-flow feature engineering.
- `src/ml/train.py` — Time-split training (`< 2026-01-01` train, `>= 2026-01-01` test) for Models 1–4 + Unified Master Model; saves `models/nepse_models.joblib` and 75-day rolling tails (`models/*_tail.csv.gz`).
- `src/ml/predict.py`, `src/ml/evaluate.py`, `src/ml/paper_trade.py` & `src/ml/quant_paper.py` — Daily scoring (`data/latest/ai_signals.{csv,md}`), per-model 5-day outcome grading (`accuracy_log.csv`, `accuracy_summary.json`), original Rs. 1,00,000 NEPSE T+2 paper trading (`paper_*`), and the **9-page Quant Strategy** paper wallet (`quant_paper_*`: log-odds blend w=0.30, extremize a=1.25, uncertainty shrink, exact round-trip NEPSE fees + CGT, break-even % + estimated days to get money back incl. T+2, quarter-Kelly sizing + KL G* ranking, 30% sector cap).
- `scripts/` — CI wrappers (`check_market.py`, `fetch_data.py`, `fetch_historical.py`, `create_index.py`, `train_models.py`, `predict_daily.py`).
- `.github/workflows/fetch-data.yml` & `pages.yml` — Scheduled collection (full compressed daily floorsheet `.csv.gz` when market closes), AI signal generation, and automatic `workflow_run`-chained Pages deployment.
- `web/index.html`, `web/accuracy.html`, `web/paper-trade.html` & `web/quant.html` — Live NEPSE AI Dashboard, Prediction Accuracy Tracker, Original Paper Trading Wallet, and new Simple/Pro **9-Page Quant Strategy Wallet** deployed to GitHub Pages.

## Install / Run / Test
```bash
pip install -r requirements.txt
python test_client.py
python scripts/train_models.py
python scripts/predict_daily.py
```

## Key Conventions & NEPSE Quirks
- Dates/timestamps use Nepal Time (`UTC+5:45`).
- NEPSE returns HTTP `200` with `0` bytes when auth/POST `id` fails; `NepseClient._request` treats empty auth responses as auth failures and retries.
- `.tmp/` is gitignored and holds the large `nepse-open-data` training archive + caches; `models/` holds compact (~1.7 MB total) artifacts for CI inference.
