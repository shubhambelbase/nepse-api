"""Pydantic models for NEPSE data"""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

_NPT_TZ = timezone(timedelta(hours=5, minutes=45))


def _npt_now() -> datetime:
    return datetime.now(_NPT_TZ).replace(tzinfo=None)


class LiveQuote(BaseModel):
    """Live trading quote or daily price for a symbol"""
    symbol: str
    ltp: Optional[Decimal] = None          # Last Traded Price / Close Price
    change: Optional[Decimal] = None       # Price change
    percent_change: Optional[Decimal] = None  # % change
    open: Optional[Decimal] = None
    high: Optional[Decimal] = None
    low: Optional[Decimal] = None
    volume: Optional[int] = None
    turnover: Optional[Decimal] = None
    prev_close: Optional[Decimal] = None
    trade_count: Optional[int] = None
    timestamp: datetime = Field(default_factory=_npt_now)

    class Config:
        populate_by_name = True


class MarketSummary(BaseModel):
    """Market summary statistics"""
    total_turnover: Optional[Decimal] = None
    total_trades: Optional[int] = None
    total_volume: Optional[int] = None
    market_status: str = "UNKNOWN"
    timestamp: datetime = Field(default_factory=_npt_now)


class NepseIndex(BaseModel):
    """NEPSE Index data"""
    index_name: str = "NEPSE Index"
    index_value: Optional[Decimal] = None
    change: Optional[Decimal] = None
    percent_change: Optional[Decimal] = None
    high: Optional[Decimal] = None
    low: Optional[Decimal] = None
    prev_close: Optional[Decimal] = None
    timestamp: datetime = Field(default_factory=_npt_now)


class FloorSheetEntry(BaseModel):
    """Single floor sheet (trade) entry"""
    contract_id: Optional[int] = None
    symbol: str
    buyer_broker: Optional[str] = None
    seller_broker: Optional[str] = None
    quantity: Optional[int] = None
    rate: Optional[Decimal] = None
    amount: Optional[Decimal] = None
    trade_date: Optional[date] = None
    timestamp: datetime = Field(default_factory=_npt_now)


class Company(BaseModel):
    """Company/Security information"""
    security_id: Optional[int] = None
    symbol: str
    company_name: Optional[str] = None
    sector: Optional[str] = None
    status: Optional[str] = None
    instrument_type: Optional[str] = None
    listing_date: Optional[date] = None
    paid_up_value: Optional[Decimal] = None
    market_price: Optional[Decimal] = None
    total_shares: Optional[int] = None
    public_shares: Optional[int] = None
    promoter_shares: Optional[int] = None
    eps: Optional[Decimal] = None
    pe_ratio: Optional[Decimal] = None
    book_value: Optional[Decimal] = None
    dividend_percent: Optional[Decimal] = None
    bonus_percent: Optional[Decimal] = None
    timestamp: datetime = Field(default_factory=_npt_now)


class MarketDepth(BaseModel):
    """Market depth (order book) for a symbol"""
    symbol: str
    bids: List[Dict[str, Any]] = Field(default_factory=list)
    asks: List[Dict[str, Any]] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=_npt_now)


class TopGainerLoser(BaseModel):
    """Top gainer/loser/turnover entry"""
    symbol: str
    ltp: Optional[Decimal] = None
    change: Optional[Decimal] = None
    percent_change: Optional[Decimal] = None
    volume: Optional[int] = None
    turnover: Optional[Decimal] = None
    rank: Optional[int] = None
    timestamp: datetime = Field(default_factory=_npt_now)


class HistoricalData(BaseModel):
    """Historical OHLCV data point"""
    symbol: str
    date: date
    open: Optional[Decimal] = None
    high: Optional[Decimal] = None
    low: Optional[Decimal] = None
    close: Optional[Decimal] = None
    volume: Optional[int] = None
    turnover: Optional[Decimal] = None
    trades: Optional[int] = None


class IndexHistory(BaseModel):
    """Historical index data point"""
    index_code: str
    date: date
    value: Optional[Decimal] = None
    change: Optional[Decimal] = None
    percent_change: Optional[Decimal] = None


class SectorSummary(BaseModel):
    """Sector-wise summary"""
    sector_name: str
    total_turnover: Optional[Decimal] = None
    total_volume: Optional[int] = None
    total_trades: Optional[int] = None
    company_count: Optional[int] = None
    top_gainer: Optional[str] = None
    top_loser: Optional[str] = None
    business_date: Optional[str] = None
    timestamp: datetime = Field(default_factory=_npt_now)


class Member(BaseModel):
    """Broker/Member information"""
    member_id: Optional[int] = None
    name: str
    code: Optional[str] = None
    status: Optional[str] = None
    timestamp: datetime = Field(default_factory=_npt_now)


# Serialization helpers
def serialize_decimal(v: Optional[Decimal]) -> Optional[float]:
    return float(v) if v is not None else None


def serialize_datetime(v: datetime) -> str:
    return v.isoformat()


def serialize_date(v: date) -> str:
    return v.isoformat()
