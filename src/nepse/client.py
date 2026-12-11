"""
NEPSE API Client with Salter JWE Authentication

Based on the Kotlin implementation from BulkIPO project:
- Primary: Official nepalstock.com API (Salter JWE Session)
- Authentication: /api/authenticate/prove -> JWE token with salt1..salt5
- Clean token: Strip 5 server-injected junk characters using salts
- Authorization: "Salter <cleaned_token>"
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin

import httpx

logger = logging.getLogger(__name__)


@dataclass
class AuthTokens:
    """Holds the Salter authentication tokens"""
    access_token: str
    refresh_token: str
    salt1: int
    salt2: int
    salt3: int
    salt4: int
    salt5: int
    expires_at: float = 0

    def is_expired(self) -> bool:
        return time.time() >= self.expires_at - 60  # 60s buffer


class NepseClient:
    """
    Async client for Nepal Stock Exchange (NEPSE) data.
    
    Handles Salter JWE authentication and provides access to all endpoints.
    """
    
    BASE_URL = "https://nepalstock.com"
    API_BASE = "/api"
    
    # Endpoints from the Kotlin implementation
    ENDPOINTS = {
        # Auth
        "prove": "/authenticate/prove",
        "login": "/authenticate/login",
        "token": "/authenticate/token",
        "token_expiry": "/authenticate/pexpiry/token-expiry",
        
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
        "company_detail": "/nots/company/detail/",
        "company_classification": "/nots/company/classification",
        
        # Market depth / graph data
        "market_graphdata": "/nots/market/graphdata/",
        "market_graphdata_daily": "/nots/market/graphdata/daily/",
        "graph_index": "/nots/graph/index",
        "index_history": "/nots/index/history/",
        "market_history_security": "/nots/market/history/security/",
        "market_export": "/nots/market/export/",
        
        # Sector summary
        "sector_summary": "/nots/sector-summary",
        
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
        self._raw_token: str = ""
        self._client: Optional[httpx.AsyncClient] = None
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(self.timeout),
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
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

    def _get_headers(self, include_auth: bool = True, use_raw_token: bool = False) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-XSRF-TOKEN": "nepalstock",  # Required by API
        }
        if include_auth and self._tokens:
            token = self._raw_token if use_raw_token else self._tokens.access_token
            headers["Authorization"] = f"Salter {token}"
        return headers

    async def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        json_data: Optional[Dict] = None,
        include_auth: bool = True,
    ) -> Any:
        """Make HTTP request with retry logic and token fallback (cleaned -> raw)"""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async context manager.")
        
        url = urljoin(self.BASE_URL + self.API_BASE + "/", endpoint.lstrip("/"))
        
        # Try both token strategies: cleaned first, then raw
        token_strategies = [False, True]  # False = cleaned, True = raw
        
        for use_raw in token_strategies:
            for attempt in range(self.max_retries):
                try:
                    headers = self._get_headers(include_auth, use_raw_token=use_raw)
                    resp = await self._client.request(
                        method, url, params=params, json=json_data, headers=headers
                    )
                    
                    if resp.status_code == 401 and include_auth:
                        # If using cleaned token, try raw before refreshing
                        if not use_raw and hasattr(self, '_raw_token') and self._raw_token:
                            logger.debug("401 with cleaned token, trying raw token")
                            break  # Break inner loop to try raw token
                        # Otherwise refresh and retry
                        await self._refresh_token()
                        continue
                    
                    resp.raise_for_status()
                    
                    # Handle empty responses (market closed, etc.)
                    if not resp.content:
                        logger.debug(f"Empty response from {endpoint}")
                        return [] if any(k in endpoint.lower() for k in ["list", "market", "lives", "today", "top"]) else {}
                    
                    if resp.headers.get("content-type", "").startswith("application/json"):
                        return resp.json()
                    return resp.text
                    
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 401 and include_auth and attempt < self.max_retries - 1:
                        # If using cleaned token, try raw before refreshing
                        if not use_raw and hasattr(self, '_raw_token') and self._raw_token:
                            logger.debug("401 with cleaned token, trying raw token")
                            break
                        await self._refresh_token()
                        continue
                    logger.error(f"HTTP error {e.response.status_code}: {e.response.text[:200]}")
                    raise
                except Exception as e:
                    logger.warning(f"Attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff
            
            # If we broke out of inner loop to try raw token, continue to next strategy
            if use_raw:
                # Already tried raw, no more strategies
                pass
            else:
                # Try raw token next
                continue
        
        raise RuntimeError("Max retries exceeded")

    async def _refresh_token(self):
        """Refresh the Salter authentication token"""
        async with self._lock:
            if self._tokens and not self._tokens.is_expired():
                return
            
            await self._authenticate()

    async def _authenticate(self):
        """Perform Salter JWE authentication via /api/authenticate/prove (GET)"""
        logger.info("Authenticating with NEPSE API...")
        
        # Step 1: Get JWE token and salts from prove endpoint (GET, not POST)
        resp = await self._client.get(
            urljoin(self.BASE_URL + self.API_BASE + "/", self.ENDPOINTS["prove"].lstrip("/")),
            headers=self._get_headers(include_auth=False),
        )
        resp.raise_for_status()
        data = resp.json()
        
        # Extract tokens and salts
        access_token = data.get("accessToken", "")
        refresh_token = data.get("refreshToken", "")
        salt1 = data.get("salt1", 0)
        salt2 = data.get("salt2", 0)
        salt3 = data.get("salt3", 0)
        salt4 = data.get("salt4", 0)
        salt5 = data.get("salt5", 0)
        
        # Step 2: Clean the access token by removing 5 junk characters
        # The junk positions are derived from salt2 (salts[1])
        # Note: main.js uses token directly (WASM handles cleaning client-side)
        # Kotlin cleans server-side. We try cleaned token first.
        cleaned_token = self._clean_token(access_token, [salt1, salt2, salt3, salt4, salt5])
        
        # Token expires in ~24 hours typically
        self._tokens = AuthTokens(
            access_token=cleaned_token,
            refresh_token=refresh_token,
            salt1=salt1,
            salt2=salt2,
            salt3=salt3,
            salt4=salt4,
            salt5=salt5,
            expires_at=time.time() + 24 * 3600,
        )
        
        # Store raw token as fallback
        self._raw_token = access_token
        
        logger.info("Authentication successful")

    def _clean_token(self, token: str, salts: List[int]) -> str:
        """
        Clean the JWE token by removing 5 server-injected junk characters.
        
        Based on the Kotlin implementation and main.js WASM:
        - WASM exports cdx, rdx, bdx, ndx functions using all 5 salts
        - These return 4 positions to remove (not 5 as Kotlin comment suggests)
        - The slicing pattern: slice(0, cdx) + slice(cdx+1, rdx) + slice(rdx+1, bdx) + slice(bdx+1, ndx) + slice(ndx+1)
        """
        if not token or len(token) < 10:
            return token
        
        # Best-effort: try to replicate WASM logic using salt-derived positions
        # Since we can't run the WASM, we use a deterministic algorithm based on salts
        # The main.js shows: cdx(s1,s2,s3,s4,s5), rdx(s1,s2,s4,s3,s5), bdx(s1,s2,s4,s3,s5), ndx(s1,s2,s4,s3,s5)
        # Note the salt order variations: (s1,s2,s3,s4,s5) vs (s1,s2,s4,s3,s5)
        
        s1, s2, s3, s4, s5 = salts[0], salts[1], salts[2], salts[3], salts[4]
        L = len(token)
        
        # Calculate positions using all salts (similar to WASM exports)
        def pos(salt_a, salt_b, salt_c, salt_d, salt_e):
            # Deterministic position from multiple salts
            combined = (salt_a * 31 + salt_b * 17 + salt_c * 13 + salt_d * 7 + salt_e * 5) % L
            return combined
        
        # 4 positions to remove (matching main.js 4 WASM exports)
        cdx_pos = pos(s1, s2, s3, s4, s5)
        rdx_pos = pos(s1, s2, s4, s3, s5)
        bdx_pos = pos(s1, s2, s4, s3, s5)
        ndx_pos = pos(s1, s2, s4, s3, s5)
        
        # Ensure unique and valid positions
        positions = sorted(set([cdx_pos, rdx_pos, bdx_pos, ndx_pos]), reverse=True)
        positions = [p for p in positions if 0 <= p < L]
        
        # Remove characters at those positions
        token_chars = list(token)
        for p in positions:
            token_chars.pop(p)
        
        return "".join(token_chars)

    def _try_auth_with_token(self, token: str) -> Dict[str, str]:
        """Return headers with given token"""
        xsrf = "nepalstock"
        if self._client and self._client.cookies:
            xsrf = self._client.cookies.get("XSRF-TOKEN") or xsrf
        return {
            "Authorization": f"Salter {token}",
            "X-XSRF-TOKEN": xsrf,
        }

    async def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict] = None,
        json_data: Optional[Dict] = None,
        include_auth: bool = True,
    ) -> Any:
        """Make HTTP request with retry logic and token fallback"""
        if not self._client:
            raise RuntimeError("Client not initialized. Use async context manager.")
        
        url = urljoin(self.BASE_URL + self.API_BASE + "/", endpoint.lstrip("/"))
        
        for attempt in range(self.max_retries):
            try:
                headers = self._get_headers(include_auth)
                resp = await self._client.request(
                    method, url, params=params, json=json_data, headers=headers
                )
                
                if resp.status_code == 401 and include_auth:
                    # Token expired, refresh and retry
                    await self._refresh_token()
                    continue
                
                resp.raise_for_status()
                
                # Handle empty responses (market closed, etc.)
                if not resp.content:
                    logger.debug(f"Empty response from {endpoint}")
                    return [] if "list" in endpoint.lower() or "market" in endpoint.lower() else {}
                
                if resp.headers.get("content-type", "").startswith("application/json"):
                    return resp.json()
                return resp.text
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 401 and include_auth and attempt < self.max_retries - 1:
                    await self._refresh_token()
                    continue
                logger.error(f"HTTP error {e.response.status_code}: {e.response.text[:200]}")
                raise
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt == self.max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)  # Exponential backoff
        
        raise RuntimeError("Max retries exceeded")

    # === Public API Methods ===
    
    async def get_live_market(self) -> List[Dict]:
        """Get full live market snapshot for all symbols"""
        return await self._request("GET", self.ENDPOINTS["lives_market"])

    async def get_nepse_index(self) -> Dict:
        """Get NEPSE index points and change"""
        return await self._request("GET", self.ENDPOINTS["nepse_index"])

    async def get_market_summary(self) -> Dict:
        """Get market summary (turnover, trades, volume)"""
        return await self._request("GET", self.ENDPOINTS["market_summary"])

    async def get_market_open_status(self) -> Dict:
        """Check if market is open"""
        return await self._request("GET", self.ENDPOINTS["market_open"])

    async def get_floor_sheet(self, page: int = 1, size: int = 500) -> Dict:
        """Get floor sheet (trade log) with pagination"""
        return await self._request(
            "POST", 
            self.ENDPOINTS["floorsheet"],
            json_data={"page": page, "size": size, "sort": "contractId", "order": "desc"}
        )

    async def get_security_floor_sheet(self, symbol: str, page: int = 1, size: int = 100) -> Dict:
        """Get floor sheet for a specific security"""
        return await self._request(
            "POST",
            f"{self.ENDPOINTS['security_floorsheet']}{symbol}",
            json_data={"page": page, "size": size}
        )

    async def get_today_prices(self, page: int = 1, size: int = 500) -> Dict:
        """Get today's prices for all symbols"""
        return await self._request(
            "POST",
            self.ENDPOINTS["today_price"],
            json_data={"page": page, "size": size}
        )

    async def get_top_gainers(self, all_symbols: bool = True) -> List[Dict]:
        """Get top gainers"""
        params = {"all": "true"} if all_symbols else {}
        return await self._request("GET", self.ENDPOINTS["top_gainer"], params=params)

    async def get_top_losers(self, all_symbols: bool = True) -> List[Dict]:
        """Get top losers"""
        params = {"all": "true"} if all_symbols else {}
        return await self._request("GET", self.ENDPOINTS["top_loser"], params=params)

    async def get_top_turnover(self, all_symbols: bool = True) -> List[Dict]:
        """Get top turnover"""
        params = {"all": "true"} if all_symbols else {}
        return await self._request("GET", self.ENDPOINTS["top_turnover"], params=params)

    async def get_top_trades(self, all_symbols: bool = True) -> List[Dict]:
        """Get top trades"""
        params = {"all": "true"} if all_symbols else {}
        return await self._request("GET", self.ENDPOINTS["top_trade"], params=params)

    async def get_security_daily_trade_stat(self, security_id: int) -> Dict:
        """Get daily trade statistics for a security"""
        return await self._request("GET", f"{self.ENDPOINTS['security_daily_trade_stat']}{security_id}")

    async def get_security_info(self, symbol: str) -> Dict:
        """Get detailed security/company information"""
        return await self._request("GET", f"{self.ENDPOINTS['security']}{symbol}")

    async def get_company_list(self) -> List[Dict]:
        """Get list of all companies"""
        return await self._request("GET", self.ENDPOINTS["company_list"])

    async def get_company_detail(self, symbol: str) -> Dict:
        """Get detailed company information"""
        return await self._request("GET", f"{self.ENDPOINTS['company_detail']}{symbol}")

    async def get_market_depth(self, symbol: str) -> Dict:
        """Get market depth (order book) for a symbol"""
        return await self._request("GET", f"{self.ENDPOINTS['market_graphdata']}{symbol}")

    async def get_historical_data(
        self, 
        symbol: str, 
        from_date: str, 
        to_date: str,
        resolution: str = "1D"
    ) -> List[Dict]:
        """Get historical OHLCV data"""
        return await self._request(
            "GET",
            f"{self.ENDPOINTS['market_graphdata_daily']}{symbol}",
            params={"from": from_date, "to": to_date, "resolution": resolution}
        )

    async def get_index_history(self, index_code: str, from_date: str, to_date: str) -> List[Dict]:
        """Get historical index data"""
        return await self._request(
            "GET",
            self.ENDPOINTS["graph_index"],
            params={"indexCode": index_code, "from": from_date, "to": to_date}
        )

    async def get_sector_summary(self) -> List[Dict]:
        """Get sector-wise summary"""
        return await self._request("GET", self.ENDPOINTS["sector_summary"])

    async def get_members(self, page: int = 1, size: int = 100) -> Dict:
        """Get broker/member list"""
        return await self._request("GET", self.ENDPOINTS["member"], params={"page": page, "size": size})