"""
CSV Storage Module for NEPSE Data

Organizes data in systematic CSV files by category and date,
plus stable date-free snapshots in data/latest/.
"""

import csv
import logging
import shutil
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from .client import npt_today
from .models import (
    LiveQuote,
    MarketSummary,
    NepseIndex,
    FloorSheetEntry,
    Company,
    MarketDepth,
    TopGainerLoser,
    HistoricalData,
    IndexHistory,
    SectorSummary,
    Member,
)

logger = logging.getLogger(__name__)


class CSVStorage:
    """Manages CSV storage for all NEPSE data categories."""

    def __init__(self, base_path: Union[str, Path] = "data"):
        self.base_path = Path(base_path)
        self._ensure_directories()

    def _ensure_directories(self):
        """Create all required subdirectories."""
        subdirs = [
            "live", "latest", "historical", "indices", "floorsheet",
            "company", "market-depth", "summary"
        ]
        for subdir in subdirs:
            (self.base_path / subdir).mkdir(parents=True, exist_ok=True)

    def _decimal_to_float(self, obj: Any) -> Any:
        """Convert Decimal and date/datetime objects for CSV serialization."""
        if isinstance(obj, Decimal):
            return float(obj)
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if isinstance(obj, dict):
            return {k: self._decimal_to_float(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._decimal_to_float(v) for v in obj]
        return obj

    def _write_csv(
        self,
        filepath: Path,
        rows: List[Dict],
        fieldnames: Optional[List[str]] = None,
        overwrite: bool = False,
    ):
        """Write rows to CSV (appending by default, or overwriting when overwrite=True)."""
        if not rows:
            return

        clean_rows = [self._decimal_to_float(r) for r in rows]
        if fieldnames is None:
            fieldnames = list(clean_rows[0].keys())

        mode = "w" if overwrite or not filepath.exists() else "a"
        write_header = mode == "w"

        with open(filepath, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerows(clean_rows)

        logger.info(f"Written {len(rows)} rows to {filepath}")

    def _sync_latest(self, source_path: Path, latest_name: str):
        """Copy the latest file to data/latest/<latest_name> for direct, date-free access."""
        if source_path.exists():
            shutil.copy2(source_path, self.base_path / "latest" / latest_name)

    def _read_csv(self, filepath: Path) -> pd.DataFrame:
        """Read CSV as DataFrame."""
        if not filepath.exists():
            return pd.DataFrame()
        return pd.read_csv(filepath)

    # === Live Data ===

    def save_live_quotes(self, quotes: List[LiveQuote], date_str: Optional[str] = None):
        """Append live quotes snapshot to dated CSV and update latest snapshot."""
        if not quotes:
            return
        date_str = date_str or npt_today()
        filepath = self.base_path / "live" / f"{date_str}_live_quotes.csv"
        rows = [q.model_dump() for q in quotes]
        self._write_csv(filepath, rows)
        self._write_csv(self.base_path / "latest" / "live_quotes.csv", rows, overwrite=True)

    def save_market_summary(self, summary: MarketSummary, date_str: Optional[str] = None):
        """Append market summary snapshot (avoiding duplicate CLOSE rows) and update latest."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "live" / f"{date_str}_market_summary.csv"
        rows = [summary.model_dump()]
        new_df = pd.DataFrame([self._decimal_to_float(r) for r in rows])
        if filepath.exists():
            existing_df = self._read_csv(filepath)
            if (
                summary.market_status == "CLOSE"
                and not existing_df.empty
                and "market_status" in existing_df.columns
                and str(existing_df.iloc[-1]["market_status"]).upper() == "CLOSE"
            ):
                existing_df = existing_df.iloc[:-1]
            combined = pd.concat([existing_df, new_df], ignore_index=True)
            combined.to_csv(filepath, index=False)
        else:
            self._write_csv(filepath, rows, overwrite=True)
        self._write_csv(self.base_path / "latest" / "market_summary.csv", rows, overwrite=True)

    def save_daily_summary_markdown(self, content: str, date_str: Optional[str] = None):
        """Save human-readable daily market summary Markdown to summary/ and latest/."""
        date_str = date_str or npt_today()
        dated_path = self.base_path / "summary" / f"{date_str}_daily_summary.md"
        latest_path = self.base_path / "latest" / "daily_summary.md"
        dated_path.write_text(content, encoding="utf-8")
        latest_path.write_text(content, encoding="utf-8")
        logger.info(f"Written daily summary report to {dated_path}")

    def save_nepse_index(
        self,
        index: Union[NepseIndex, List[NepseIndex]],
        date_str: Optional[str] = None,
        is_closed: bool = False,
    ):
        """Append NEPSE index snapshot(s) (or overwrite final CLOSE snapshot) and update latest."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "live" / f"{date_str}_nepse_index.csv"
        items = index if isinstance(index, list) else [index]
        rows = [i.model_dump() for i in items]
        self._write_csv(filepath, rows, overwrite=is_closed)
        self._write_csv(self.base_path / "latest" / "nepse_index.csv", rows, overwrite=True)

    # === Floor Sheet ===

    def save_floor_sheet(
        self,
        entries: List[FloorSheetEntry],
        date_str: Optional[str] = None,
        is_full_day: bool = False,
    ):
        """
        Save floor sheet entries to dated CSV/CSV.GZ (deduplicated by contract_id)
        and keep data/latest/floorsheet.csv capped at the latest 1,000 rows for quick viewing.
        """
        if not entries:
            return
        date_str = date_str or npt_today()
        gz_path = self.base_path / "floorsheet" / f"{date_str}_floorsheet.csv.gz"
        csv_path = self.base_path / "floorsheet" / f"{date_str}_floorsheet.csv"
        new_rows = [self._decimal_to_float(e.model_dump()) for e in entries]
        new_df = pd.DataFrame(new_rows)

        if is_full_day:
            if "contract_id" in new_df.columns:
                new_df = new_df.drop_duplicates(subset=["contract_id"], keep="last")
            new_df.to_csv(gz_path, index=False, compression="gzip")
            if csv_path.exists():
                csv_path.unlink()
            logger.info(f"Saved full-day floor sheet ({len(new_df)} unique contracts) to {gz_path}")
            latest_df = new_df.head(1000)
        else:
            existing_df = pd.DataFrame()
            if gz_path.exists():
                existing_df = pd.read_csv(gz_path)
            elif csv_path.exists():
                existing_df = self._read_csv(csv_path)
            combined = pd.concat([existing_df, new_df], ignore_index=True) if not existing_df.empty else new_df
            if "contract_id" in combined.columns:
                combined = combined.drop_duplicates(subset=["contract_id"], keep="last")
            combined.to_csv(gz_path, index=False, compression="gzip")
            if csv_path.exists():
                csv_path.unlink()
            logger.info(f"Updated {gz_path} ({len(combined)} unique contracts)")
            latest_df = combined.head(1000)

        latest_df.to_csv(self.base_path / "latest" / "floorsheet.csv", index=False)

    # === Today's Prices ===

    def save_today_prices(self, prices: List[LiveQuote], date_str: Optional[str] = None):
        """Save latest daily prices snapshot for the date and update latest snapshot."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "live" / f"{date_str}_today_prices.csv"
        self._write_csv(filepath, [p.model_dump() for p in prices], overwrite=True)
        self._sync_latest(filepath, "today_prices.csv")

    # === Top Lists ===

    def save_top_gainers(self, gainers: List[TopGainerLoser], date_str: Optional[str] = None):
        """Save top gainers to dated CSV and update latest snapshot."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "summary" / f"{date_str}_top_gainers.csv"
        self._write_csv(filepath, [g.model_dump() for g in gainers], overwrite=True)
        self._sync_latest(filepath, "top_gainers.csv")

    def save_top_losers(self, losers: List[TopGainerLoser], date_str: Optional[str] = None):
        """Save top losers to dated CSV and update latest snapshot."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "summary" / f"{date_str}_top_losers.csv"
        self._write_csv(filepath, [l.model_dump() for l in losers], overwrite=True)
        self._sync_latest(filepath, "top_losers.csv")

    def save_top_turnover(self, turnover: List[TopGainerLoser], date_str: Optional[str] = None):
        """Save top turnover to dated CSV and update latest snapshot."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "summary" / f"{date_str}_top_turnover.csv"
        self._write_csv(filepath, [t.model_dump() for t in turnover], overwrite=True)
        self._sync_latest(filepath, "top_turnover.csv")

    # === Company Data ===

    def save_company_list(self, companies: List[Company]):
        """Save company master list and copy to data/latest/companies.csv."""
        filepath = self.base_path / "company" / "companies.csv"
        self._write_csv(filepath, [c.model_dump() for c in companies], overwrite=True)
        self._sync_latest(filepath, "companies.csv")

    def save_company_detail(self, company: Company):
        """Save detailed company info."""
        filepath = self.base_path / "company" / f"company_details_{company.symbol}.csv"
        self._write_csv(filepath, [company.model_dump()], overwrite=True)

    # === Historical Data ===

    def save_historical_data(self, symbol: str, data: List[HistoricalData]):
        """Save historical OHLCV data for a symbol, deduplicated and sorted by date."""
        if not data:
            return
        filepath = self.base_path / "historical" / f"{symbol}_historical.csv"
        new_rows = [self._decimal_to_float(d.model_dump()) for d in data]

        if filepath.exists():
            existing_df = self._read_csv(filepath)
            new_df = pd.DataFrame(new_rows)
            combined = pd.concat([existing_df, new_df], ignore_index=True)
            if "date" in combined.columns:
                combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date")
            combined.to_csv(filepath, index=False)
            logger.info(f"Updated {filepath} ({len(combined)} total records)")
        else:
            new_df = pd.DataFrame(new_rows)
            if "date" in new_df.columns:
                new_df = new_df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
            new_df.to_csv(filepath, index=False)
            logger.info(f"Written {len(new_df)} rows to {filepath}")

    def save_index_history(self, index_code: str, data: List[IndexHistory]):
        """Save historical index data, deduplicated by date."""
        if not data:
            return
        filepath = self.base_path / "indices" / f"{index_code}_history.csv"
        new_rows = [self._decimal_to_float(d.model_dump()) for d in data]
        if filepath.exists():
            existing_df = self._read_csv(filepath)
            new_df = pd.DataFrame(new_rows)
            combined = pd.concat([existing_df, new_df], ignore_index=True)
            if "date" in combined.columns:
                combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date")
            combined.to_csv(filepath, index=False)
        else:
            self._write_csv(filepath, new_rows, overwrite=True)

    def save_daily_indices(self, indices: List[Dict], date_str: Optional[str] = None):
        """Save daily index snapshot."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "indices" / f"{date_str}_indices.csv"
        self._write_csv(filepath, indices, overwrite=True)

    # === Market Depth ===

    def save_market_depth(self, depth: MarketDepth, date_str: Optional[str] = None):
        """Save market depth for a symbol."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "market-depth" / f"{depth.symbol}_{date_str}_depth.csv"

        rows = []
        for bid in depth.bids:
            rows.append({
                "symbol": depth.symbol,
                "side": "bid",
                "price": bid.get("price"),
                "quantity": bid.get("quantity"),
                "orders": bid.get("orders"),
                "timestamp": depth.timestamp,
            })
        for ask in depth.asks:
            rows.append({
                "symbol": depth.symbol,
                "side": "ask",
                "price": ask.get("price"),
                "quantity": ask.get("quantity"),
                "orders": ask.get("orders"),
                "timestamp": depth.timestamp,
            })

        self._write_csv(filepath, rows, overwrite=True)

    # === Sector Summary ===

    def save_sector_summary(self, sectors: List[SectorSummary], date_str: Optional[str] = None):
        """Save sector summary to dated CSV and update latest snapshot."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "summary" / f"{date_str}_sector_summary.csv"
        self._write_csv(filepath, [s.model_dump() for s in sectors], overwrite=True)
        self._sync_latest(filepath, "sector_summary.csv")

    # === Members/Brokers ===

    def save_members(self, members: List[Member]):
        """Save broker/member list."""
        filepath = self.base_path / "company" / "members.csv"
        self._write_csv(filepath, [m.model_dump() for m in members], overwrite=True)

    # === Read Methods ===

    def get_latest_live_quotes(self, date_str: Optional[str] = None) -> pd.DataFrame:
        """Get latest live quotes."""
        date_str = date_str or npt_today()
        filepath = self.base_path / "live" / f"{date_str}_live_quotes.csv"
        return self._read_csv(filepath)

    def get_historical_data(self, symbol: str) -> pd.DataFrame:
        """Get historical data for a symbol."""
        filepath = self.base_path / "historical" / f"{symbol}_historical.csv"
        return self._read_csv(filepath)

    def get_company_list(self) -> pd.DataFrame:
        """Get company master list."""
        filepath = self.base_path / "company" / "companies.csv"
        return self._read_csv(filepath)

    def get_floor_sheet(self, date_str: Optional[str] = None) -> pd.DataFrame:
        """Get floor sheet for a date (supports .csv.gz and .csv)."""
        date_str = date_str or npt_today()
        gz_path = self.base_path / "floorsheet" / f"{date_str}_floorsheet.csv.gz"
        if gz_path.exists():
            return pd.read_csv(gz_path)
        csv_path = self.base_path / "floorsheet" / f"{date_str}_floorsheet.csv"
        return self._read_csv(csv_path)

    def list_available_dates(self, category: str) -> List[str]:
        """List available dates for a category (supports both .csv and .csv.gz)."""
        cat_path = self.base_path / category
        if not cat_path.exists():
            return []
        dates = set()
        for pattern in ("*.csv", "*.csv.gz"):
            for f in cat_path.glob(pattern):
                parts = f.name.split("_")
                if parts and len(parts[0]) == 10 and parts[0][4] == "-":
                    dates.add(parts[0])
        return sorted(dates)
