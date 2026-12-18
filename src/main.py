#!/usr/bin/env python3
"""
NEPSE API Data Fetcher

Main entry point for fetching and storing NEPSE data.
Can be run manually or via GitHub Actions.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from nepse.client import NepseClient, npt_today
from nepse.storage import CSVStorage
from nepse.models import (
    LiveQuote, MarketSummary, NepseIndex, FloorSheetEntry,
    Company, TopGainerLoser, HistoricalData, SectorSummary,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _to_decimal(val: Any) -> Optional[Decimal]:
    if val is None or val == "":
        return None
    try:
        return Decimal(str(val))
    except Exception:
        return None


def _to_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except Exception:
        return None


def _parse_quote(item: Dict[str, Any]) -> LiveQuote:
    ltp = _to_decimal(
        item.get("ltp")
        if item.get("ltp") is not None
        else item.get("lastTradedPrice")
        if item.get("lastTradedPrice") is not None
        else item.get("closePrice")
        if item.get("closePrice") is not None
        else item.get("lastUpdatedPrice")
    )
    prev_close = _to_decimal(
        item.get("previousClose")
        if item.get("previousClose") is not None
        else item.get("previousDayClosePrice")
        if item.get("previousDayClosePrice") is not None
        else item.get("prevClose")
    )
    change = _to_decimal(item.get("change") if item.get("change") is not None else item.get("pointChange"))
    if change is None and ltp is not None and prev_close is not None:
        change = ltp - prev_close

    pct = _to_decimal(
        item.get("percentageChange")
        if item.get("percentageChange") is not None
        else item.get("percentChange")
        if item.get("percentChange") is not None
        else item.get("pctChange")
    )
    if pct is None and change is not None and prev_close and prev_close != 0:
        pct = round((change / prev_close) * Decimal("100"), 2)

    return LiveQuote(
        symbol=item.get("symbol", ""),
        ltp=ltp,
        change=change,
        percent_change=pct,
        open=_to_decimal(item.get("openPrice") if item.get("openPrice") is not None else item.get("open")),
        high=_to_decimal(item.get("highPrice") if item.get("highPrice") is not None else item.get("high")),
        low=_to_decimal(item.get("lowPrice") if item.get("lowPrice") is not None else item.get("low")),
        volume=_to_int(
            item.get("totalTradeQuantity")
            if item.get("totalTradeQuantity") is not None
            else item.get("totalTradedQuantity")
            if item.get("totalTradedQuantity") is not None
            else item.get("volume")
        ),
        turnover=_to_decimal(
            item.get("totalTradeValue")
            if item.get("totalTradeValue") is not None
            else item.get("totalTradedValue")
            if item.get("totalTradedValue") is not None
            else item.get("turnover")
        ),
        prev_close=prev_close,
        trade_count=_to_int(item.get("totalTrades") if item.get("totalTrades") is not None else item.get("tradeCount")),
    )


def _parse_market_summary(
    summary_items: List[Dict[str, Any]],
    market_status: str,
    quotes: Optional[List[LiveQuote]] = None,
) -> Optional[MarketSummary]:
    if not summary_items:
        return None
    lookup = {str(item.get("detail", "")).lower(): item.get("value") for item in summary_items if isinstance(item, dict)}

    def find_val(keyword: str) -> Any:
        for k, v in lookup.items():
            if keyword in k:
                return v
        return None

    advancers = decliners = unchanged = None
    if quotes:
        advancers = sum(1 for q in quotes if q.change is not None and q.change > 0)
        decliners = sum(1 for q in quotes if q.change is not None and q.change < 0)
        unchanged = sum(1 for q in quotes if q.change is not None and q.change == 0)

    return MarketSummary(
        total_turnover=_to_decimal(find_val("turnover")),
        total_trades=_to_int(find_val("transaction")),
        total_volume=_to_int(find_val("traded shares")),
        total_scrips_traded=_to_int(find_val("scrips traded")),
        total_market_cap=_to_decimal(find_val("total market capitalization")),
        total_float_market_cap=_to_decimal(find_val("float market capitalization")),
        advancers=advancers,
        decliners=decliners,
        unchanged=unchanged,
        market_status=market_status,
    )


def _fmt_num(val: Any, decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    try:
        num = float(val)
        if decimals == 0:
            return f"{int(round(num)):,}"
        return f"{num:,.{decimals}f}"
    except Exception:
        return str(val)


def _build_daily_summary_markdown(
    report_date: str,
    summary: Optional[MarketSummary],
    indices: List[NepseIndex],
    gainers: List[TopGainerLoser],
    losers: List[TopGainerLoser],
    turnover: List[TopGainerLoser],
    sectors: List[SectorSummary],
) -> str:
    lines: List[str] = [
        f"# NEPSE Daily Market Summary ({report_date})",
        "",
        f"Market status: **{summary.market_status if summary else 'UNKNOWN'}**",
        "",
    ]

    if indices:
        lines.extend([
            "## Indices",
            "",
            "| Index | Value | Change | Change % | High | Low |",
            "|-------|------:|-------:|---------:|-----:|----:|",
        ])
        for idx in indices:
            lines.append(
                f"| {idx.index_name} | {_fmt_num(idx.index_value)} | "
                f"{_fmt_num(idx.change)} | {_fmt_num(idx.percent_change)}% | "
                f"{_fmt_num(idx.high)} | {_fmt_num(idx.low)} |"
            )
        lines.append("")

    if summary:
        lines.extend([
            "## Market Overview",
            "",
            "| Metric | Value |",
            "|--------|------:|",
            f"| Total Turnover (Rs.) | {_fmt_num(summary.total_turnover)} |",
            f"| Total Traded Shares | {_fmt_num(summary.total_volume, 0)} |",
            f"| Total Transactions | {_fmt_num(summary.total_trades, 0)} |",
            f"| Total Scrips Traded | {_fmt_num(summary.total_scrips_traded, 0)} |",
            f"| Total Market Cap (Rs.) | {_fmt_num(summary.total_market_cap)} |",
            f"| Float Market Cap (Rs.) | {_fmt_num(summary.total_float_market_cap)} |",
            f"| Advancing Stocks | {_fmt_num(summary.advancers, 0)} |",
            f"| Declining Stocks | {_fmt_num(summary.decliners, 0)} |",
            f"| Unchanged Stocks | {_fmt_num(summary.unchanged, 0)} |",
            "",
        ])

    if gainers:
        lines.extend([
            "## Top Gainers",
            "",
            "| Symbol | LTP | Change | Change % | Volume |",
            "|--------|----:|-------:|---------:|-------:|",
        ])
        for g in gainers[:10]:
            lines.append(
                f"| {g.symbol} | {_fmt_num(g.ltp)} | {_fmt_num(g.change)} | "
                f"{_fmt_num(g.percent_change)}% | {_fmt_num(g.volume, 0)} |"
            )
        lines.append("")

    if losers:
        lines.extend([
            "## Top Losers",
            "",
            "| Symbol | LTP | Change | Change % | Volume |",
            "|--------|----:|-------:|---------:|-------:|",
        ])
        for item in losers[:10]:
            lines.append(
                f"| {item.symbol} | {_fmt_num(item.ltp)} | {_fmt_num(item.change)} | "
                f"{_fmt_num(item.percent_change)}% | {_fmt_num(item.volume, 0)} |"
            )
        lines.append("")

    if turnover:
        lines.extend([
            "## Top Turnover",
            "",
            "| Symbol | Close | Turnover (Rs.) | Volume | Change % |",
            "|--------|------:|---------------:|-------:|---------:|",
        ])
        for t in turnover[:10]:
            lines.append(
                f"| {t.symbol} | {_fmt_num(t.ltp)} | {_fmt_num(t.turnover)} | "
                f"{_fmt_num(t.volume, 0)} | {_fmt_num(t.percent_change)}% |"
            )
        lines.append("")

    if sectors:
        lines.extend([
            "## Sector Performance",
            "",
            "| Sector | Turnover (Rs.) | Volume | Trades | Companies | Top Gainer | Top Loser |",
            "|--------|---------------:|-------:|-------:|----------:|------------|-----------|",
        ])
        sorted_sectors = sorted(
            sectors,
            key=lambda s: float(s.total_turnover or 0),
            reverse=True,
        )
        for s in sorted_sectors:
            lines.append(
                f"| {s.sector_name} | {_fmt_num(s.total_turnover)} | "
                f"{_fmt_num(s.total_volume, 0)} | {_fmt_num(s.total_trades, 0)} | "
                f"{_fmt_num(s.company_count, 0)} | {s.top_gainer or 'N/A'} | {s.top_loser or 'N/A'} |"
            )
        lines.append("")

    return "\n".join(lines)


async def fetch_all_data(storage: CSVStorage, client: NepseClient, today: Optional[str] = None) -> Dict[str, int]:
    """Fetch all available NEPSE datasets and return counts saved per dataset."""
    saved_counts: Dict[str, int] = {}

    # 0. Determine market status & trading date
    market_status = "UNKNOWN"
    try:
        status_data = await client.get_market_open_status()
        if isinstance(status_data, dict):
            market_status = str(status_data.get("isOpen", "UNKNOWN")).upper()
            if today is None and status_data.get("asOf"):
                today = str(status_data["asOf"])[:10]
    except Exception as e:
        logger.warning(f"Could not fetch market status: {e}")

    today = today or npt_today()
    logger.info(f"Fetching NEPSE data for {today} (market status: {market_status})")

    # 1. Live market snapshot (empty list outside trading hours)
    logger.info("Fetching live market...")
    live_by_symbol: Dict[str, LiveQuote] = {}
    try:
        live_data = await client.get_live_market()
        if live_data:
            quotes = [_parse_quote(item) for item in live_data if item.get("symbol")]
            if quotes:
                storage.save_live_quotes(quotes, today)
                saved_counts["live_quotes"] = len(quotes)
                live_by_symbol = {q.symbol: q for q in quotes}
                logger.info(f"Saved {len(quotes)} live quotes")
        else:
            logger.info("Live market returned 0 entries (normal when market is closed)")
    except Exception as e:
        logger.error(f"Error fetching live market: {e}")

    # 2. Fetch raw market summary (saved after today_prices so breadth counts are included)
    logger.info("Fetching market summary...")
    raw_summary_data: List[Dict[str, Any]] = []
    try:
        raw_summary_data = await client.get_market_summary()
    except Exception as e:
        logger.error(f"Error fetching market summary: {e}")

    # 3. NEPSE Indices
    logger.info("Fetching NEPSE indices...")
    saved_indices: List[NepseIndex] = []
    try:
        index_items = await client.get_nepse_index()
        if index_items:
            saved_indices = [
                NepseIndex(
                    index_name=str(item.get("index", "NEPSE Index")),
                    index_value=_to_decimal(
                        item.get("close") if item.get("close") is not None else item.get("currentValue")
                    ),
                    change=_to_decimal(item.get("change")),
                    percent_change=_to_decimal(
                        item.get("perChange") if item.get("perChange") is not None else item.get("percentChange")
                    ),
                    high=_to_decimal(item.get("high")),
                    low=_to_decimal(item.get("low")),
                    prev_close=_to_decimal(item.get("previousClose")),
                )
                for item in index_items
                if isinstance(item, dict)
            ]
            if saved_indices:
                storage.save_nepse_index(saved_indices, today, is_closed=(market_status == "CLOSE"))
                saved_counts["nepse_index"] = len(saved_indices)
                logger.info(f"Saved {len(saved_indices)} index records")
    except Exception as e:
        logger.error(f"Error fetching NEPSE indices: {e}")

    # 4. Today's prices (0-indexed pagination, 'content' key)
    logger.info("Fetching today's prices...")
    price_by_symbol: Dict[str, LiveQuote] = dict(live_by_symbol)
    report_date = today
    try:
        page = 0
        all_prices: List[LiveQuote] = []
        price_date = today
        while True:
            price_data = await client.get_today_prices(page=page, size=500)
            items = price_data.get("content", []) if isinstance(price_data, dict) else []
            if not items:
                break
            if page == 0 and items[0].get("businessDate"):
                price_date = str(items[0]["businessDate"])
                report_date = price_date
            for item in items:
                if item.get("symbol"):
                    q = _parse_quote(item)
                    all_prices.append(q)
                    price_by_symbol[q.symbol] = q
            if price_data.get("last") is True or len(items) < 500:
                break
            page += 1

        if all_prices:
            storage.save_today_prices(all_prices, price_date)
            saved_counts["today_prices"] = len(all_prices)
            logger.info(f"Saved {len(all_prices)} today prices for {price_date}")
    except Exception as e:
        logger.error(f"Error fetching today prices: {e}")

    # 4b. Save enriched market summary (includes scrips, market cap, and advancers/decliners)
    saved_summary: Optional[MarketSummary] = None
    if raw_summary_data:
        saved_summary = _parse_market_summary(
            raw_summary_data,
            market_status,
            quotes=list(price_by_symbol.values()),
        )
        if saved_summary:
            storage.save_market_summary(saved_summary, report_date)
            saved_counts["market_summary"] = 1
            logger.info("Saved enriched market summary")

    # 5. Top lists (enriched with volume/turnover/change from price_by_symbol)
    logger.info("Fetching top lists...")
    g_list: List[TopGainerLoser] = []
    l_list: List[TopGainerLoser] = []
    t_list: List[TopGainerLoser] = []
    try:
        def _build_top_row(idx: int, item: Dict[str, Any]) -> TopGainerLoser:
            sym = item.get("symbol", "")
            ref = price_by_symbol.get(sym)
            ltp = _to_decimal(
                item.get("ltp")
                if item.get("ltp") is not None
                else item.get("closingPrice")
                if item.get("closingPrice") is not None
                else item.get("cp")
            ) or (ref.ltp if ref else None)
            change = _to_decimal(
                item.get("pointChange") if item.get("pointChange") is not None else item.get("change")
            )
            if change is None and ref:
                change = ref.change
            pct = _to_decimal(
                item.get("percentageChange")
                if item.get("percentageChange") is not None
                else item.get("percentChange")
            )
            if pct is None and ref:
                pct = ref.percent_change
            vol = _to_int(item.get("volume")) or (ref.volume if ref else None)
            tov = _to_decimal(item.get("turnover")) or (ref.turnover if ref else None)
            return TopGainerLoser(
                symbol=sym,
                ltp=ltp,
                change=change,
                percent_change=pct,
                volume=vol,
                turnover=tov,
                rank=idx + 1,
            )

        gainers = await client.get_top_gainers(all_symbols=False)
        if gainers:
            g_list = [_build_top_row(idx, g) for idx, g in enumerate(gainers) if g.get("symbol")]
            if g_list:
                storage.save_top_gainers(g_list, report_date)
                saved_counts["top_gainers"] = len(g_list)
                logger.info(f"Saved {len(g_list)} top gainers")

        losers = await client.get_top_losers(all_symbols=False)
        if losers:
            l_list = [_build_top_row(idx, l) for idx, l in enumerate(losers) if l.get("symbol")]
            if l_list:
                storage.save_top_losers(l_list, report_date)
                saved_counts["top_losers"] = len(l_list)
                logger.info(f"Saved {len(l_list)} top losers")

        turnover = await client.get_top_turnover(all_symbols=False)
        if turnover:
            t_list = [_build_top_row(idx, t) for idx, t in enumerate(turnover) if t.get("symbol")]
            if t_list:
                storage.save_top_turnover(t_list, report_date)
                saved_counts["top_turnover"] = len(t_list)
                logger.info(f"Saved {len(t_list)} top turnover")
    except Exception as e:
        logger.error(f"Error fetching top lists: {e}")

    # 6. Floor sheet (fetches ALL pages when market is closed so Model 3 has 100% of daily trades)
    logger.info("Fetching floor sheet...")
    try:
        first_page = await client.get_floor_sheet(page=0, size=500)
        fs_wrapper = first_page.get("floorsheets", {}) if isinstance(first_page, dict) else {}
        fs_items = list(fs_wrapper.get("content", [])) if isinstance(fs_wrapper, dict) else []
        total_pages = int(fs_wrapper.get("totalPages", 1)) if isinstance(fs_wrapper, dict) else 1
        fetch_all_pages = (market_status == "CLOSE") and total_pages > 1

        if fetch_all_pages:
            logger.info(f"Market closed: fetching all {total_pages} floor sheet pages...")
            sem = asyncio.Semaphore(4)

            async def _fetch_fs_page(p: int) -> List[Dict[str, Any]]:
                async with sem:
                    data = await client.get_floor_sheet(page=p, size=500)
                    wrap = data.get("floorsheets", {}) if isinstance(data, dict) else {}
                    return wrap.get("content", []) if isinstance(wrap, dict) else []

            extra_pages = await asyncio.gather(*[_fetch_fs_page(p) for p in range(1, total_pages)])
            for page_items in extra_pages:
                fs_items.extend(page_items)

        if fs_items:
            fs_date = str(fs_items[0].get("businessDate") or today)
            entries = [
                FloorSheetEntry(
                    contract_id=_to_int(item.get("contractId")),
                    symbol=item.get("stockSymbol") or item.get("symbol", ""),
                    buyer_broker_id=str(item.get("buyerMemberId")) if item.get("buyerMemberId") is not None else None,
                    seller_broker_id=str(item.get("sellerMemberId")) if item.get("sellerMemberId") is not None else None,
                    buyer_broker=item.get("buyerBrokerName") or item.get("buyerMemberId"),
                    seller_broker=item.get("sellerBrokerName") or item.get("sellerMemberId"),
                    quantity=_to_int(item.get("contractQuantity") or item.get("quantity")),
                    rate=_to_decimal(item.get("contractRate") or item.get("rate")),
                    amount=_to_decimal(item.get("contractAmount") or item.get("amount")),
                    trade_date=item.get("businessDate"),
                )
                for item in fs_items
                if item.get("stockSymbol") or item.get("symbol")
            ]
            if entries:
                storage.save_floor_sheet(entries, fs_date, is_full_day=fetch_all_pages)
                saved_counts["floorsheet"] = len(entries)
                logger.info(f"Saved {len(entries)} floor sheet entries for {fs_date}")
    except Exception as e:
        logger.error(f"Error fetching floor sheet: {e}")

    # 7. Company list (enriched with latest market_price where available)
    logger.info("Fetching company list...")
    company_sector_map: Dict[str, str] = {}
    sector_company_counts: Dict[str, int] = {}
    try:
        companies = await client.get_company_list()
        if companies:
            c_list: List[Company] = []
            for c in companies:
                sym = c.get("symbol", "")
                if not sym:
                    continue
                sector = c.get("sectorName") or c.get("sector")
                if sector:
                    company_sector_map[sym] = sector
                    sector_company_counts[sector] = sector_company_counts.get(sector, 0) + 1
                ref = price_by_symbol.get(sym)
                c_list.append(
                    Company(
                        security_id=_to_int(c.get("id")),
                        symbol=sym,
                        company_name=c.get("companyName") or c.get("name"),
                        sector=sector,
                        status=c.get("status"),
                        instrument_type=c.get("instrumentType"),
                        market_price=ref.ltp if ref else None,
                        website=c.get("website") or None,
                        email=c.get("companyEmail") or None,
                        regulatory_body=c.get("regulatoryBody") or None,
                    )
                )
            if c_list:
                storage.save_company_list(c_list)
                saved_counts["companies"] = len(c_list)
                logger.info(f"Saved {len(c_list)} companies")
    except Exception as e:
        logger.error(f"Error fetching company list: {e}")

    # 8. Sector summary (enriched with company_count, top_gainer, top_loser)
    logger.info("Fetching sector summary...")
    s_list: List[SectorSummary] = []
    try:
        sector_quotes: Dict[str, List[LiveQuote]] = {}
        for sym, q in price_by_symbol.items():
            sec = company_sector_map.get(sym)
            if sec and q.percent_change is not None:
                sector_quotes.setdefault(sec, []).append(q)

        sectors = await client.get_sector_summary()
        if sectors:
            for s in sectors:
                sname = s.get("sectorName") or s.get("name", "")
                bdate = s.get("businessDate")
                tov = _to_decimal(
                    s.get("turnOverValues") if s.get("turnOverValues") is not None else s.get("totalTurnover")
                )
                if not sname or (bdate == "1970-01-01" and (tov is None or tov == 0)):
                    continue
                quotes_in_sector = sector_quotes.get(sname, [])
                top_g = max(quotes_in_sector, key=lambda q: q.percent_change).symbol if quotes_in_sector else None
                top_l = min(quotes_in_sector, key=lambda q: q.percent_change).symbol if quotes_in_sector else None
                s_list.append(
                    SectorSummary(
                        sector_name=sname,
                        total_turnover=tov,
                        total_volume=_to_int(
                            s.get("turnOverVolume") if s.get("turnOverVolume") is not None else s.get("totalVolume")
                        ),
                        total_trades=_to_int(
                            s.get("totalTransaction")
                            if s.get("totalTransaction") is not None
                            else s.get("totalTrades")
                        ),
                        company_count=sector_company_counts.get(sname),
                        top_gainer=top_g,
                        top_loser=top_l,
                        business_date=bdate,
                    )
                )
            if s_list:
                storage.save_sector_summary(s_list, report_date)
                saved_counts["sector_summary"] = len(s_list)
                logger.info(f"Saved {len(s_list)} sector summaries")
    except Exception as e:
        logger.error(f"Error fetching sector summary: {e}")

    # 9. Human-readable daily summary Markdown report
    if saved_summary or saved_indices or g_list or s_list:
        report_md = _build_daily_summary_markdown(
            report_date=report_date,
            summary=saved_summary,
            indices=saved_indices,
            gainers=g_list,
            losers=l_list,
            turnover=t_list,
            sectors=s_list,
        )
        storage.save_daily_summary_markdown(report_md, report_date)
        saved_counts["daily_summary_md"] = 1

    return saved_counts


async def fetch_historical_data(
    storage: CSVStorage,
    client: NepseClient,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    limit: int = 100,
) -> int:
    """Fetch historical daily OHLCV data for listed companies."""
    logger.info("Fetching historical data...")
    companies_df = storage.get_company_list()
    if companies_df.empty:
        companies = await client.get_company_list()
        if not companies:
            logger.warning("No company list available")
            return 0
        # Prioritize active ('A') companies first
        companies = sorted(companies, key=lambda c: 0 if c.get("status") == "A" else 1)
        pairs = [
            (str(c["symbol"]), int(c["id"]))
            for c in companies
            if c.get("symbol") and c.get("id") is not None
        ]
    else:
        if "status" in companies_df.columns:
            companies_df = companies_df.assign(_active=(companies_df["status"] == "A").astype(int)).sort_values("_active", ascending=False)
        if "security_id" in companies_df.columns:
            pairs = [
                (str(row["symbol"]), int(row["security_id"]))
                for _, row in companies_df.dropna(subset=["symbol", "security_id"]).iterrows()
            ]
        else:
            pairs = [(str(sym), sym) for sym in companies_df["symbol"].dropna().tolist()]

    logger.info(f"Fetching historical data for up to {min(len(pairs), limit)} symbols...")
    saved_symbols = 0

    for symbol, sec_id in pairs[:limit]:
        try:
            hist = await client.get_historical_data(sec_id, from_date=from_date, to_date=to_date)
            if hist:
                h_list = [
                    HistoricalData(
                        symbol=symbol,
                        date=h.get("businessDate") or h.get("date"),
                        open=_to_decimal(h.get("openPrice") if h.get("openPrice") is not None else h.get("open")),
                        high=_to_decimal(h.get("highPrice") if h.get("highPrice") is not None else h.get("high")),
                        low=_to_decimal(h.get("lowPrice") if h.get("lowPrice") is not None else h.get("low")),
                        close=_to_decimal(h.get("closePrice") if h.get("closePrice") is not None else h.get("close")),
                        volume=_to_int(
                            h.get("totalTradedQuantity") if h.get("totalTradedQuantity") is not None else h.get("volume")
                        ),
                    )
                    for h in hist
                    if h.get("businessDate") or h.get("date")
                ]
                if h_list:
                    storage.save_historical_data(symbol, h_list)
                    saved_symbols += 1
        except Exception as e:
            logger.debug(f"Error fetching historical for {symbol}: {e}")
            continue

    logger.info(f"Saved historical data for {saved_symbols} symbols")
    return saved_symbols


def create_api_index(data_path: Path):
    """Create index.json for GitHub Pages and direct API consumers."""
    repo = os.environ.get("GITHUB_REPOSITORY", "shubhambelbase/nepse-api")
    available_dates = sorted({
        *CSVStorage(data_path).list_available_dates("live"),
        *CSVStorage(data_path).list_available_dates("summary"),
        *CSVStorage(data_path).list_available_dates("floorsheet"),
    })
    index = {
        "name": "NEPSE API",
        "description": "Nepal Stock Exchange data API",
        "updated": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "latest_date": available_dates[-1] if available_dates else None,
        "available_dates": available_dates[-30:],
        "latest_endpoints": {
            "daily_summary_report": "data/latest/daily_summary.md",
            "ai_signals_report": "data/latest/ai_signals.md",
            "ai_signals_csv": "data/latest/ai_signals.csv",
            "accuracy_log": "data/latest/accuracy_log.csv",
            "accuracy_summary": "data/latest/accuracy_summary.json",
            "paper_trades": "data/latest/paper_trades.csv",
            "paper_positions": "data/latest/paper_positions.csv",
            "paper_summary": "data/latest/paper_summary.json",
            "today_prices": "data/latest/today_prices.csv",
            "nepse_index": "data/latest/nepse_index.csv",
            "market_summary": "data/latest/market_summary.csv",
            "floor_sheet": "data/latest/floorsheet.csv",
            "top_gainers": "data/latest/top_gainers.csv",
            "top_losers": "data/latest/top_losers.csv",
            "top_turnover": "data/latest/top_turnover.csv",
            "companies": "data/latest/companies.csv",
            "sectors": "data/latest/sector_summary.csv",
        },
        "dated_endpoints": {
            "live_quotes": "data/live/YYYY-MM-DD_live_quotes.csv",
            "market_summary": "data/live/YYYY-MM-DD_market_summary.csv",
            "nepse_index": "data/live/YYYY-MM-DD_nepse_index.csv",
            "today_prices": "data/live/YYYY-MM-DD_today_prices.csv",
            "floor_sheet": "data/floorsheet/YYYY-MM-DD_floorsheet.csv.gz",
            "top_gainers": "data/summary/YYYY-MM-DD_top_gainers.csv",
            "top_losers": "data/summary/YYYY-MM-DD_top_losers.csv",
            "top_turnover": "data/summary/YYYY-MM-DD_top_turnover.csv",
            "companies": "data/company/companies.csv",
            "sectors": "data/summary/YYYY-MM-DD_sector_summary.csv",
            "historical": "data/historical/SYMBOL_historical.csv",
        },
        "raw_csv_base": f"https://raw.githubusercontent.com/{repo}/main/data/",
    }

    (data_path / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    logger.info("Created API index.json")


async def main():
    parser = argparse.ArgumentParser(description="Fetch NEPSE data")
    parser.add_argument("--historical", action="store_true", help="Also fetch historical data")
    parser.add_argument("--date", type=str, help="Target date (YYYY-MM-DD), defaults to NPT today")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--username", type=str, help="NEPSE username (or set NEPSE_USERNAME env)")
    parser.add_argument("--password", type=str, help="NEPSE password (or set NEPSE_PASSWORD env)")
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    storage = CSVStorage(data_path)

    async with NepseClient(username=args.username, password=args.password) as client:
        saved = await fetch_all_data(storage, client, args.date)
        if not saved:
            raise RuntimeError("No NEPSE data was saved from any endpoint.")

        if args.historical:
            await fetch_historical_data(storage, client)

    create_api_index(data_path)
    logger.info(f"Done! Saved datasets: {saved}")


if __name__ == "__main__":
    asyncio.run(main())
