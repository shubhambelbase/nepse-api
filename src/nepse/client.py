"""
NEPSE API Client with Salter JWE Authentication.

Primary: Official nepalstock.com API (Salter JWE Session)
- Authentication: GET /api/authenticate/prove -> JWE token with salt1..salt5
- Clean token: Strip 5 server-injected junk characters matching css.wasm
- Authorization: "Salter <cleaned_token>"
- POST endpoints require a dynamic payload {"id": ...} derived from
  /api/nots/nepse-data/market-open and the session salts.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urljoin

import httpx

logger = logging.getLogger(__name__)

NPT_TZ = timezone(timedelta(hours=5, minutes=45))

# Lookup table extracted from nepalstock.com/assets/prod/css.wasm
_WASM_TABLE = (
    5, 8, 4, 7, 9, 4, 6, 9, 5, 5, 6, 5, 3,
    5, 4, 4, 9, 6, 6, 8, 8, 6, 8, 6, 5, 8,
    4, 9, 5, 9, 8, 5, 3, 4, 7, 7, 4, 7, 3,
)

# Dummy lookup table from nepalstock.com frontend utilsService.getDummyData()
_DUMMY_DATA = (
    147, 117, 239, 143, 157, 312, 161, 612, 512, 804,
    411, 527, 170, 511, 421, 667, 764, 621, 301, 106,
    133, 793, 411, 511, 312, 423, 344, 346, 653, 758,
    342, 222, 236, 811, 711, 611, 122, 447, 128, 199,
    183, 135, 489, 703, 800, 745, 152, 863, 134, 211,
    142, 564, 375, 793, 212, 153, 138, 153, 648, 611,
    151, 649, 318, 143, 117, 756, 119, 141, 717, 113,
    112, 146, 162, 660, 693, 261, 362, 354, 251, 641,
    157, 178, 631, 192, 734, 445, 192, 883, 187, 122,
    591, 731, 852, 384, 565, 596, 451, 772, 624, 691,
)


def npt_today() -> str:
    """Return today's date (YYYY-MM-DD) in Nepal Time (UTC+5:45)."""
    return datetime.now(NPT_TZ).date().isoformat()


def npt_now() -> datetime:
    """Return current naive datetime in Nepal Time (UTC+5:45)."""
    return datetime.now(NPT_TZ).replace(tzinfo=None)


@dataclass
class AuthTokens:
    """Holds the Salter authentication tokens and session salts."""
    access_token: str
    refresh_token: str
    salt1: int
    salt2: int
    salt3: int
    salt4: int
    salt5: int
    expires_at: float = 0.0

    @property
    def salts(self) -> List[int]:
        return [self.salt1, self.salt2, self.salt3, self.salt4, self.salt5]

    def is_expired(self) -> bool:
        return time.time() >= self.expires_at - 60  # 60s buffer


class NepseClient:
    """
    Async client for Nepal Stock Exchange (NEPSE) data.

    Handles Salter JWE authentication, css.wasm-equivalent token cleaning,
    and dynamic POST payload ID calculation.
    """

    BASE_URL = "https://nepalstock.com"
    API_BASE = "/api"

    ENDPOINTS = {
        # Auth
        "prove": "/authenticate/prove",
        "login": "/authenticate/login",
        "token": "/authenticate/token",

        # Live market data
        "lives_market": "/nots/lives-market",
        "nepse_index": "/nots/nepse-index",
        "market_summary": "/nots/market-summary/",
        "market_open": "/nots/nepse-data/market-open",

        # Floor sheet
        "floorsheet": "/nots/nepse-data/floorsheet",
        "security_floorsheet": "/nots/security/floorsheet/",

        # Today's prices
        "today_price": "/nots/nepse-data/today-price",
        "todays_price": "/nots/nepse-data/todays-price/",

        # Top gainers/losers/turnover
        "top_turnover": "/nots/top-ten/turnover",
        "top_trade": "/nots/top-ten/trade",
        "top_transaction": "/nots/top-ten/transaction",
        "top_gainer": "/nots/top-ten/top-gainer",
        "top_loser": "/nots/top-ten/top-loser",

        # Security/Company data
        "security_daily_trade_stat": "/nots/securityDailyTradeStat/",
        "security": "/nots/security/",
        "company_list": "/nots/company/list",
        "company_detail": "/nots/security/",
        "company_classification": "/nots/security/classification",

        # Market depth / graph data
        "market_depth": "/nots/nepse-data/marketdepth/",
        "market_graphdata": "/nots/market/graphdata/",
        "market_graphdata_daily": "/nots/market/graphdata/daily/",
        "graph_index": "/nots/graph/index",
        "index_history": "/nots/index/history/",

        # Sector summary
        "sector_summary": "/nots/sectorwise",

        # Member/broker
        "member": "/nots/member",
        "member_dealer": "/nots/member/dealer",
    }

    def __init__(
        self,
        username: Optional[str] = None,
        password: Optional[str] = None,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        self.username = username
        self.password = password
        self.timeout = timeout
        self.max_retries = max_retries
        self._tokens: Optional[AuthTokens] = None
        self._client: Optional[httpx.AsyncClient] = None
        self._lock = asyncio.Lock()
        self._symbol_id_map: Optional[Dict[str, int]] = None
        self._market_open_cache: Optional[Dict[str, Any]] = None
        self._market_open_fetched_at: float = 0.0

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout),
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                ),
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
                "Origin": self.BASE_URL,
                "Referer": f"{self.BASE_URL}/",
            },
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._client:
            await self._client.aclose()

    def _get_headers(self, include_auth: bool = True, has_json: bool = False) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if has_json:
            headers["Content-Type"] = "application/json"
        if include_auth and self._tokens:
            headers["Authorization"] = f"Salter {self._tokens.access_token}"
        return headers

    async def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        include_auth: bool = True,
    ) -> Any:
        """Make HTTP request with automatic token initialization, refresh, and retry."""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async context manager.")

        url = urljoin(self.BASE_URL + self.API_BASE + "/", endpoint.lstrip("/"))

        for attempt in range(self.max_retries):
            if include_auth and (not self._tokens or self._tokens.is_expired()):
                await self._refresh_token()

            try:
                headers = self._get_headers(include_auth=include_auth, has_json=json_data is not None)
                resp = await self._client.request(
                    method, url, params=params, json=json_data, headers=headers
                )

                # NEPSE returns 401 OR 200 with 0 bytes when auth/payload is rejected
                if include_auth and (resp.status_code == 401 or len(resp.content) == 0):
                    logger.warning(
                        f"Auth/empty response ({resp.status_code}, {len(resp.content)}B) "
                        f"from {endpoint}; refreshing token (attempt {attempt + 1}/{self.max_retries})"
                    )
                    await self._refresh_token(force=True)
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                resp.raise_for_status()

                if not resp.content:
                    return {}

                content_type = resp.headers.get("content-type", "")
                if "json" in content_type or resp.text.lstrip().startswith(("{", "[")):
                    return resp.json()
                return resp.text

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 401 and include_auth and attempt < self.max_retries - 1:
                    await self._refresh_token(force=True)
                    continue
                logger.error(f"HTTP error {e.response.status_code} on {endpoint}: {e.response.text[:200]}")
                raise
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed on {endpoint}: {e}")
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

        raise RuntimeError(f"Failed to fetch {endpoint} after {self.max_retries} attempts (empty/unauthorized response)")

    async def _refresh_token(self, force: bool = False):
        """Refresh the Salter authentication token."""
        async with self._lock:
            if not force and self._tokens and not self._tokens.is_expired():
                return
            await self._authenticate()

    async def _authenticate(self):
        """Perform Salter JWE authentication via GET /api/authenticate/prove."""
        logger.info("Authenticating with NEPSE API...")
        if not self._client:
            raise RuntimeError("Client not initialized. Use async context manager.")

        url = urljoin(self.BASE_URL + self.API_BASE + "/", self.ENDPOINTS["prove"].lstrip("/"))
        resp = await self._client.get(url)
        resp.raise_for_status()
        data = resp.json()

        access_token = data.get("accessToken", "")
        refresh_token = data.get("refreshToken", "")
        salt1 = int(data.get("salt1", 0))
        salt2 = int(data.get("salt2", 0))
        salt3 = int(data.get("salt3", 0))
        salt4 = int(data.get("salt4", 0))
        salt5 = int(data.get("salt5", 0))

        cleaned_access = self._clean_token(access_token, [salt1, salt2, salt3, salt4, salt5])
        cleaned_refresh = self._clean_token(refresh_token, [salt2, salt1, salt3, salt5, salt4])

        # Refresh proactively every 30 minutes even though JWE lasts longer
        self._tokens = AuthTokens(
            access_token=cleaned_access,
            refresh_token=cleaned_refresh,
            salt1=salt1,
            salt2=salt2,
            salt3=salt3,
            salt4=salt4,
            salt5=salt5,
            expires_at=time.time() + 1800,
        )
        # Clear cached market-open id so POST payloads re-sync after token refresh
        self._market_open_cache = None
        self._market_open_fetched_at = 0.0
        logger.info("Authentication successful")

    @staticmethod
    def _clean_token(token: str, salts: List[int]) -> str:
        """
        Clean a NEPSE Salter token by removing 5 server-injected junk characters.

        Replicates the exact WebAssembly logic in nepalstock.com/assets/prod/css.wasm
        (exports: cdx, rdx, bdx, ndx, mdx).
        """
        if not token or len(token) < 130 or len(salts) < 5:
            return token

        s2 = salts[1]
        d0 = s2 % 10
        d1 = (s2 // 10) % 10
        d2 = (s2 // 100) % 10
        table_idx = d0 + d1 + d2
        if table_idx >= len(_WASM_TABLE):
            return token

        v = _WASM_TABLE[table_idx]
        cdx = v + 22
        rdx = d1 + d2 + v + 32
        bdx = d1 + d2 + v + 60
        ndx = d1 + v + 88
        mdx = d2 + v + 110

        return (
            token[:cdx]
            + token[cdx + 1:rdx]
            + token[rdx + 1:bdx]
            + token[bdx + 1:ndx]
            + token[ndx + 1:mdx]
            + token[mdx + 1:]
        )

    async def _compute_post_id(self, mode: str) -> int:
        """
        Compute the dynamic POST payload {"id": ...} expected by NEPSE endpoints.

        Modes:
          - 'today_price': uses threshold i % 10 < 5 -> salt[1] vs salt[3]
          - 'floorsheet':  uses threshold i % 10 < 4 -> salt[1] vs salt[3]
          - 'graph_index': uses threshold i % 10 < 5 -> salt[3] vs salt[1]
          - 'graphdata':   uses base dummy id directly
        """
        if not self._tokens:
            await self._refresh_token()

        if not self._market_open_cache or (time.time() - self._market_open_fetched_at) > 60:
            self._market_open_cache = await self.get_market_open_status()
            self._market_open_fetched_at = time.time()

        market_open = self._market_open_cache
        market_id = int(market_open.get("id", 0)) if isinstance(market_open, dict) else 0
        npt_day = datetime.now(NPT_TZ).day
        dummy_offset = _DUMMY_DATA[market_id % len(_DUMMY_DATA)]
        base_i = dummy_offset + market_id + 2 * npt_day

        if mode == "graphdata":
            return base_i

        salts = self._tokens.salts
        if mode == "today_price":
            idx = 1 if (base_i % 10 < 5) else 3
        elif mode == "floorsheet":
            idx = 1 if (base_i % 10 < 4) else 3
        elif mode == "graph_index":
            idx = 3 if (base_i % 10 < 5) else 1
        else:
            return base_i

        return base_i + salts[idx] * npt_day - salts[idx - 1]

    async def _resolve_security_id(self, symbol_or_id: Union[int, str]) -> int:
        """Resolve a stock symbol (e.g., 'NABIL') or numeric ID to NEPSE's numeric security ID."""
        if isinstance(symbol_or_id, int):
            return symbol_or_id
        if str(symbol_or_id).isdigit():
            return int(symbol_or_id)

        symbol = str(symbol_or_id).upper().strip()
        if self._symbol_id_map is None:
            companies = await self.get_company_list()
            self._symbol_id_map = {
                str(c.get("symbol", "")).upper(): int(c["id"])
                for c in companies
                if c.get("symbol") and c.get("id") is not None
            }

        if symbol not in self._symbol_id_map:
            raise ValueError(f"Unknown NEPSE symbol: {symbol}")
        return self._symbol_id_map[symbol]

    # === Public API Methods ===

    async def get_live_market(self) -> List[Dict]:
        """Get full live market snapshot for all symbols (returns [] when market is closed)."""
        data = await self._request("GET", self.ENDPOINTS["lives_market"])
        return data if isinstance(data, list) else []

    async def get_nepse_index(self) -> List[Dict]:
        """Get NEPSE indices (NEPSE Index, Sensitive, Float, Sensitive Float)."""
        data = await self._request("GET", self.ENDPOINTS["nepse_index"])
        return data if isinstance(data, list) else ([data] if isinstance(data, dict) and data else [])

    async def get_market_summary(self) -> List[Dict]:
        """Get market summary metrics list (turnover, shares, transactions, etc.)."""
        data = await self._request("GET", self.ENDPOINTS["market_summary"])
        return data if isinstance(data, list) else []

    async def get_market_open_status(self) -> Dict:
        """Check if market is open (returns {'isOpen': 'OPEN'|'CLOSE', 'asOf': ..., 'id': ...})."""
        data = await self._request("GET", self.ENDPOINTS["market_open"])
        return data if isinstance(data, dict) else {}

    async def get_floor_sheet(self, page: int = 0, size: int = 500) -> Dict:
        """Get floor sheet (trade log) with 0-based pagination."""
        payload_id = await self._compute_post_id("floorsheet")
        return await self._request(
            "POST",
            self.ENDPOINTS["floorsheet"],
            params={"page": page, "size": size, "sort": "contractId,desc"},
            json_data={"id": payload_id},
        )

    async def get_security_floor_sheet(self, security_id: Union[int, str], page: int = 0, size: int = 100) -> Dict:
        """Get floor sheet for a specific security ID or symbol."""
        sec_id = await self._resolve_security_id(security_id)
        payload_id = await self._compute_post_id("floorsheet")
        return await self._request(
            "POST",
            f"{self.ENDPOINTS['security_floorsheet']}{sec_id}",
            params={"page": page, "size": size, "sort": "contractId,asc"},
            json_data={"id": payload_id},
        )

    async def get_today_prices(self, page: int = 0, size: int = 500) -> Dict:
        """Get today's prices for all symbols with 0-based pagination."""
        payload_id = await self._compute_post_id("today_price")
        return await self._request(
            "POST",
            self.ENDPOINTS["today_price"],
            params={"page": page, "size": size},
            json_data={"id": payload_id},
        )

    async def get_top_gainers(self, all_symbols: bool = True) -> List[Dict]:
        """Get top gainers."""
        params = {"all": "true" if all_symbols else "false"}
        data = await self._request("GET", self.ENDPOINTS["top_gainer"], params=params)
        return data if isinstance(data, list) else []

    async def get_top_losers(self, all_symbols: bool = True) -> List[Dict]:
        """Get top losers."""
        params = {"all": "true" if all_symbols else "false"}
        data = await self._request("GET", self.ENDPOINTS["top_loser"], params=params)
        return data if isinstance(data, list) else []

    async def get_top_turnover(self, all_symbols: bool = True) -> List[Dict]:
        """Get top turnover stocks."""
        params = {"all": "true" if all_symbols else "false"}
        data = await self._request("GET", self.ENDPOINTS["top_turnover"], params=params)
        return data if isinstance(data, list) else []

    async def get_top_trades(self, all_symbols: bool = True) -> List[Dict]:
        """Get top traded-shares stocks."""
        params = {"all": "true" if all_symbols else "false"}
        data = await self._request("GET", self.ENDPOINTS["top_trade"], params=params)
        return data if isinstance(data, list) else []

    async def get_security_daily_trade_stat(self, security_id: int) -> Any:
        """Get daily trade statistics for a security ID."""
        return await self._request("GET", f"{self.ENDPOINTS['security_daily_trade_stat']}{security_id}")

    async def get_security_info(self, security_id: Union[int, str]) -> Dict:
        """Get detailed security/company information."""
        sec_id = await self._resolve_security_id(security_id)
        return await self._request("GET", f"{self.ENDPOINTS['security']}{sec_id}")

    async def get_company_list(self) -> List[Dict]:
        """Get list of all listed companies."""
        data = await self._request("GET", self.ENDPOINTS["company_list"])
        return data if isinstance(data, list) else []

    async def get_company_detail(self, security_id: Union[int, str]) -> Dict:
        """Get detailed company information by ID or symbol."""
        return await self.get_security_info(security_id)

    async def get_market_depth(self, security_id: Union[int, str]) -> Dict:
        """Get market depth (order book) for a security ID or symbol."""
        sec_id = await self._resolve_security_id(security_id)
        return await self._request("GET", f"{self.ENDPOINTS['market_depth']}{sec_id}")

    async def get_historical_data(
        self,
        symbol_or_id: Union[int, str],
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> List[Dict]:
        """
        Get daily historical OHLCV data for a symbol or security ID (~1 year returned by NEPSE).
        Optionally filters by from_date / to_date (YYYY-MM-DD).
        """
        sec_id = await self._resolve_security_id(symbol_or_id)
        payload_id = await self._compute_post_id("graphdata")
        data = await self._request(
            "POST",
            f"{self.ENDPOINTS['market_graphdata']}{sec_id}",
            json_data={"id": payload_id},
        )
        if not isinstance(data, list):
            return []
        if from_date or to_date:
            filtered = []
            for row in data:
                bdate = row.get("businessDate", "")
                if from_date and bdate < from_date:
                    continue
                if to_date and bdate > to_date:
                    continue
                filtered.append(row)
            return filtered
        return data

    async def get_index_history(self, index_code: str, from_date: str, to_date: str) -> List[Dict]:
        """Get historical index data."""
        payload_id = await self._compute_post_id("graph_index")
        data = await self._request(
            "POST",
            self.ENDPOINTS["graph_index"],
            params={"indexCode": index_code, "startDate": from_date, "endDate": to_date},
            json_data={"id": payload_id},
        )
        return data if isinstance(data, list) else []

    async def get_sector_summary(self, business_date: Optional[str] = None) -> List[Dict]:
        """Get sector-wise summary."""
        params = {"businessDate": business_date} if business_date else None
        data = await self._request("GET", self.ENDPOINTS["sector_summary"], params=params)
        return data if isinstance(data, list) else []

    async def get_members(self, page: int = 0, size: int = 100) -> Dict:
        """Get broker/member list."""
        return await self._request("GET", self.ENDPOINTS["member"], params={"page": page, "size": size})
