"""
CSV Storage Module for NEPSE Data

Organizes data in systematic CSV files by category and date.
Structure:
data/
  live/
    YYYY-MM-DD_live_quotes.csv
    YYYY-MM-DD_market_summary.csv
    YYYY-MM-DD_nepse_index.csv
  historical/
    SYMBOL_YYYY-MM-DD.csv
  indices/
    YYYY-MM-DD_indices.csv
  floorsheet/
    YYYY-MM-DD_floorsheet.csv
  company/
    companies.csv
    company_details_SYMBOL.csv
  market-depth/
    SYMBOL_YYYY-MM-DD_depth.csv
  summary/
    YYYY-MM-DD_sector_summary.csv
    YYYY-MM-DD_top_gainers.csv
    YYYY-MM-DD_top_losers.csv
    YYYY-MM-DD_top_turnover.csv
"""

import csv
import logging
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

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
    """Manages CSV storage for all NEPSE data categories"""
    
    def __init__(self, base_path: Union[str, Path] = "data"):
        self.base_path = Path(base_path)
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Create all required subdirectories"""
        subdirs = [
            "live", "historical", "indices", "floorsheet",
            "company", "market-depth", "summary"
        ]
        for subdir in subdirs:
            (self.base_path / subdir).mkdir(parents=True, exist_ok=True)
    
    def _decimal_to_float(self, obj: Any) -> Any:
        """Convert Decimal to float for CSV serialization"""
        if isinstance(obj, Decimal):
            return float(obj)
        if isinstance(obj, (datetime, date)):
            return obj.isoformat()
        if isinstance(obj, dict):
            return {k: self._decimal_to_float(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._decimal_to_float(v) for v in obj]
        return obj
    
    def _write_csv(self, filepath: Path, rows: List[Dict], fieldnames: Optional[List[str]] = None):
        """Write rows to CSV, appending if file exists"""
        if not rows:
            return
        
        # Prepare rows for writing
        clean_rows = [self._decimal_to_float(r) for r in rows]
        
        if fieldnames is None:
            fieldnames = list(clean_rows[0].keys())
        
        file_exists = filepath.exists()
        
        with open(filepath, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerows(clean_rows)
        
        logger.info(f"Written {len(rows)} rows to {filepath}")
    
    def _read_csv(self, filepath: Path) -> pd.DataFrame:
        """Read CSV as DataFrame"""
        if not filepath.exists():
            return pd.DataFrame()
        return pd.read_csv(filepath)
    
    # === Live Data ===
    
    def save_live_quotes(self, quotes: List[LiveQuote], date_str: Optional[str] = None):
        """Save live quotes to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "live" / f"{date_str}_live_quotes.csv"
        
        rows = [q.model_dump() for q in quotes]
        self._write_csv(filepath, rows)
    
    def save_market_summary(self, summary: MarketSummary, date_str: Optional[str] = None):
        """Save market summary to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "live" / f"{date_str}_market_summary.csv"
        
        self._write_csv(filepath, [summary.model_dump()])
    
    def save_nepse_index(self, index: NepseIndex, date_str: Optional[str] = None):
        """Save NEPSE index to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "live" / f"{date_str}_nepse_index.csv"
        
        self._write_csv(filepath, [index.model_dump()])
    
    # === Floor Sheet ===
    
    def save_floor_sheet(self, entries: List[FloorSheetEntry], date_str: Optional[str] = None):
        """Save floor sheet entries to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "floorsheet" / f"{date_str}_floorsheet.csv"
        
        rows = [e.model_dump() for e in entries]
        self._write_csv(filepath, rows)
    
    # === Today's Prices ===
    
    def save_today_prices(self, prices: List[LiveQuote], date_str: Optional[str] = None):
        """Save today's prices to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "live" / f"{date_str}_today_prices.csv"
        
        rows = [p.model_dump() for p in prices]
        self._write_csv(filepath, rows)
    
    # === Top Lists ===
    
    def save_top_gainers(self, gainers: List[TopGainerLoser], date_str: Optional[str] = None):
        """Save top gainers to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "summary" / f"{date_str}_top_gainers.csv"
        
        rows = [g.model_dump() for g in gainers]
        self._write_csv(filepath, rows)
    
    def save_top_losers(self, losers: List[TopGainerLoser], date_str: Optional[str] = None):
        """Save top losers to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "summary" / f"{date_str}_top_losers.csv"
        
        rows = [l.model_dump() for l in losers]
        self._write_csv(filepath, rows)
    
    def save_top_turnover(self, turnover: List[TopGainerLoser], date_str: Optional[str] = None):
        """Save top turnover to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "summary" / f"{date_str}_top_turnover.csv"
        
        rows = [t.model_dump() for t in turnover]
        self._write_csv(filepath, rows)
    
    # === Company Data ===
    
    def save_company_list(self, companies: List[Company]):
        """Save company master list (overwrites)"""
        filepath = self.base_path / "company" / "companies.csv"
        rows = [c.model_dump() for c in companies]
        
        # Write fresh (not append)
        if rows:
            clean_rows = [self._decimal_to_float(r) for r in rows]
            fieldnames = list(clean_rows[0].keys())
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(clean_rows)
            logger.info(f"Written {len(companies)} companies to {filepath}")
    
    def save_company_detail(self, company: Company):
        """Save detailed company info"""
        filepath = self.base_path / "company" / f"company_details_{company.symbol}.csv"
        self._write_csv(filepath, [company.model_dump()])
    
    # === Historical Data ===
    
    def save_historical_data(self, symbol: str, data: List[HistoricalData]):
        """Save historical OHLCV data for a symbol"""
        filepath = self.base_path / "historical" / f"{symbol}_historical.csv"
        rows = [d.model_dump() for d in data]
        self._write_csv(filepath, rows)
    
    def save_index_history(self, index_code: str, data: List[IndexHistory]):
        """Save historical index data"""
        filepath = self.base_path / "indices" / f"{index_code}_history.csv"
        rows = [d.model_dump() for d in data]
        self._write_csv(filepath, rows)
    
    def save_daily_indices(self, indices: List[Dict], date_str: Optional[str] = None):
        """Save daily index snapshot"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "indices" / f"{date_str}_indices.csv"
        self._write_csv(filepath, indices)
    
    # === Market Depth ===
    
    def save_market_depth(self, depth: MarketDepth, date_str: Optional[str] = None):
        """Save market depth for a symbol"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "market-depth" / f"{depth.symbol}_{date_str}_depth.csv"
        
        # Flatten bids and asks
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
        
        self._write_csv(filepath, rows)
    
    # === Sector Summary ===
    
    def save_sector_summary(self, sectors: List[SectorSummary], date_str: Optional[str] = None):
        """Save sector summary to dated CSV"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "summary" / f"{date_str}_sector_summary.csv"
        
        rows = [s.model_dump() for s in sectors]
        self._write_csv(filepath, rows)
    
    # === Members/Brokers ===
    
    def save_members(self, members: List[Member]):
        """Save broker/member list"""
        filepath = self.base_path / "company" / "members.csv"
        rows = [m.model_dump() for m in members]
        
        if rows:
            clean_rows = [self._decimal_to_float(r) for r in rows]
            fieldnames = list(clean_rows[0].keys())
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(clean_rows)
            logger.info(f"Written {len(members)} members to {filepath}")
    
    # === Read Methods ===
    
    def get_latest_live_quotes(self, date_str: Optional[str] = None) -> pd.DataFrame:
        """Get latest live quotes"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "live" / f"{date_str}_live_quotes.csv"
        return self._read_csv(filepath)
    
    def get_historical_data(self, symbol: str) -> pd.DataFrame:
        """Get historical data for a symbol"""
        filepath = self.base_path / "historical" / f"{symbol}_historical.csv"
        return self._read_csv(filepath)
    
    def get_company_list(self) -> pd.DataFrame:
        """Get company master list"""
        filepath = self.base_path / "company" / "companies.csv"
        return self._read_csv(filepath)
    
    def get_floor_sheet(self, date_str: Optional[str] = None) -> pd.DataFrame:
        """Get floor sheet for a date"""
        if date_str is None:
            date_str = date.today().isoformat()
        filepath = self.base_path / "floorsheet" / f"{date_str}_floorsheet.csv"
        return self._read_csv(filepath)
    
    def list_available_dates(self, category: str) -> List[str]:
        """List available dates for a category"""
        cat_path = self.base_path / category
        if not cat_path.exists():
            return []
        dates = set()
        for f in cat_path.glob("*.csv"):
            # Extract date from filename (YYYY-MM-DD_...)
            parts = f.stem.split("_")
            if parts and len(parts[0]) == 10 and parts[0][4] == "-":
                dates.add(parts[0])
        return sorted(dates)