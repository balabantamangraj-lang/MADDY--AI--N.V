"""
broker_feed.py — Read-Only Angel One SmartAPI Data Adapter for Maddy AI.

Safety Guarantees:
  - READ_ONLY = True (ZERO order placement, modify, cancel, or GTT write APIs)
  - Zero extra pip dependencies (pure Python stdlib + pandas)
  - Built-in RFC 6238 TOTP generator (no pyotp required)
  - Respects SmartAPI rate limit (<= 3 historical requests/sec)
  - Automatic transparent fallback to yfinance when secrets are missing or API fails

Required Secrets (ONLY needed when enabling live broker data — NEVER hardcode):
  - ANGEL_API_KEY       : SmartAPI app API key
  - ANGEL_CLIENT_ID     : Angel One client code
  - ANGEL_PIN           : Trading MPIN / PIN
  - ANGEL_TOTP_SECRET   : Base32 TOTP secret from SmartAPI 2FA setup
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import struct
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

READ_ONLY = True  # Hard lock: this module NEVER places or modifies orders.

ANGEL_BASE_URL = "https://apiconnect.angelbroking.com"
ANGEL_SCRIP_MASTER_URL = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)

# Standard NSE index tokens (fallback if scrip master lookup differs)
INDEX_TOKEN_MAP: Dict[str, Tuple[str, str, str]] = {
    "^NSEI": ("NSE", "NIFTY 50", "99926000"),
    "^NSEBANK": ("NSE", "Nifty Bank", "99926009"),
    "^INDIAVIX": ("NSE", "India VIX", "99926017"),
}

INTERVAL_MAP: Dict[str, str] = {
    "1d": "ONE_DAY",
    "1h": "ONE_HOUR",
    "15m": "FIFTEEN_MINUTE",
    "5m": "FIVE_MINUTE",
    "1m": "ONE_MINUTE",
}

_REQUIRED_SECRETS = (
    "ANGEL_API_KEY",
    "ANGEL_CLIENT_ID",
    "ANGEL_PIN",
    "ANGEL_TOTP_SECRET",
)

_SCRIP_CACHE: Dict[str, Tuple[str, str, str]] = {}
_SCRIP_CACHE_TS: float = 0.0
_SCRIP_TTL_SEC = 12 * 3600  # 12 hours


def _get_secret(key: str) -> str:
    """Read secret from environment variables (GitHub Actions) or Streamlit secrets."""
    val = os.environ.get(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st  # Optional import for headless GitHub Actions

        sval = st.secrets.get(key, "")
        return str(sval).strip() if sval is not None else ""
    except Exception:
        return ""


def get_broker_credentials() -> Dict[str, str]:
    """Return Angel One credential dictionary (empty strings if missing)."""
    return {k: _get_secret(k) for k in _REQUIRED_SECRETS}


def is_broker_configured() -> bool:
    """True only when all 4 required Angel One secrets are set."""
    creds = get_broker_credentials()
    return all(bool(creds.get(k)) for k in _REQUIRED_SECRETS)


def generate_totp(secret: str, interval: int = 30, digits: int = 6, for_time: Optional[float] = None) -> str:
    """Generate RFC 6238 TOTP code using pure Python stdlib."""
    cleaned = "".join(secret.strip().upper().split())
    padding = (-len(cleaned)) % 8
    key = base64.b32decode(cleaned + ("=" * padding), casefold=True)
    ts = int((time.time() if for_time is None else for_time) // interval)
    msg = struct.pack(">Q", ts)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % (10 ** digits)
    return str(code).zfill(digits)


def _period_to_dates(period: str = "2y") -> Tuple[str, str]:
    """Convert yfinance-style period ('2y', '15mo', '6mo', '90d') to IST SmartAPI date strings."""
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    p = str(period).strip().lower()
    if p.endswith("mo"):
        days = int(p[:-2]) * 31
    elif p.endswith("y"):
        days = int(p[:-1]) * 366
    elif p.endswith("d"):
        days = int(p[:-1])
    else:
        days = 730
    start = now - timedelta(days=days)
    return start.strftime("%Y-%m-%d 09:15"), now.strftime("%Y-%m-%d 15:30")


def _http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 20,
) -> Dict[str, Any]:
    """Minimal JSON HTTP helper using urllib."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw)


def _candles_to_ohlcv(candles: List[List[Any]]) -> pd.DataFrame:
    """Convert Angel One SmartAPI candle rows to Maddy AI clean OHLCV DataFrame."""
    if not candles:
        return pd.DataFrame()
    df = pd.DataFrame(candles, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.set_index("Date")
    df.index = df.index.tz_localize(None)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[~df.index.duplicated(keep="last")]
    return df.sort_index()


def _base_headers(api_key: str, jwt_token: Optional[str] = None) -> Dict[str, str]:
    """Standard headers required by Angel One SmartAPI."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-UserType": "USER",
        "X-SourceID": "WEB",
        "X-ClientLocalIP": "127.0.0.1",
        "X-ClientPublicIP": "127.0.0.1",
        "X-MACAddress": "00:00:00:00:00:00",
        "X-PrivateKey": api_key,
    }
    if jwt_token:
        headers["Authorization"] = f"Bearer {jwt_token}"
    return headers


class AngelReadOnlyClient:
    """Read-Only Angel One SmartAPI client (historical candles + LTP quotes only)."""

    def __init__(self, creds: Optional[Dict[str, str]] = None) -> None:
        self.creds = creds if creds is not None else get_broker_credentials()
        self.jwt_token: Optional[str] = None

    def login(self) -> bool:
        """Authenticate using Client Code + PIN + auto-generated TOTP."""
        api_key = self.creds.get("ANGEL_API_KEY", "")
        client_id = self.creds.get("ANGEL_CLIENT_ID", "")
        pin = self.creds.get("ANGEL_PIN", "")
        totp_secret = self.creds.get("ANGEL_TOTP_SECRET", "")
        if not all([api_key, client_id, pin, totp_secret]):
            return False

        totp_code = generate_totp(totp_secret)
        payload = {"clientcode": client_id, "password": pin, "totp": totp_code}
        res = _http_json(
            f"{ANGEL_BASE_URL}/rest/auth/angelbroking/user/v1/loginByPassword",
            method="POST",
            payload=payload,
            headers=_base_headers(api_key),
        )
        if res.get("status") and isinstance(res.get("data"), dict):
            self.jwt_token = res["data"].get("jwtToken")
            return bool(self.jwt_token)
        return False

    def logout(self) -> None:
        """Close active session cleanly."""
        if not self.jwt_token:
            return
        try:
            _http_json(
                f"{ANGEL_BASE_URL}/rest/secure/angelbroking/user/v1/logout",
                method="POST",
                payload={"clientcode": self.creds.get("ANGEL_CLIENT_ID", "")},
                headers=_base_headers(self.creds.get("ANGEL_API_KEY", ""), self.jwt_token),
                timeout=10,
            )
        except Exception:
            pass
        finally:
            self.jwt_token = None

    def _load_scrip_map(self) -> Dict[str, Tuple[str, str, str]]:
        """Download and cache Angel One NSE equity symbol -> (exchange, tradingsymbol, token)."""
        global _SCRIP_CACHE, _SCRIP_CACHE_TS
        now = time.time()
        if _SCRIP_CACHE and (now - _SCRIP_CACHE_TS) < _SCRIP_TTL_SEC:
            return _SCRIP_CACHE

        req = urllib.request.Request(ANGEL_SCRIP_MASTER_URL, method="GET")
        with urllib.request.urlopen(req, timeout=30) as resp:
            items = json.loads(resp.read().decode("utf-8"))

        mapping: Dict[str, Tuple[str, str, str]] = {}
        for row in items:
            if row.get("exch_seg") == "NSE":
                sym = str(row.get("symbol", "")).upper().strip()
                tok = str(row.get("token", "")).strip()
                if sym.endswith("-EQ") and tok:
                    base = sym[:-3]
                    mapping[f"{base}.NS"] = ("NSE", sym, tok)
        if mapping:
            _SCRIP_CACHE = mapping
            _SCRIP_CACHE_TS = now
        return mapping

    def resolve_symbol(self, yf_ticker: str) -> Optional[Tuple[str, str, str]]:
        """Map Yahoo ticker (e.g. 'HAL.NS' or '^NSEI') to (exchange, tradingsymbol, token)."""
        t = yf_ticker.upper().strip()
        if t in INDEX_TOKEN_MAP:
            return INDEX_TOKEN_MAP[t]
        scrip_map = self._load_scrip_map()
        return scrip_map.get(t)

    def fetch_ohlcv(self, yf_ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
        """Fetch historical OHLCV candles for one ticker (read-only)."""
        if not self.jwt_token:
            return pd.DataFrame()
        resolved = self.resolve_symbol(yf_ticker)
        angel_interval = INTERVAL_MAP.get(interval, "ONE_DAY")
        if not resolved:
            return pd.DataFrame()

        exchange, _, token = resolved
        from_dt, to_dt = _period_to_dates(period)
        payload = {
            "exchange": exchange,
            "symboltoken": token,
            "interval": angel_interval,
            "fromdate": from_dt,
            "todate": to_dt,
        }
        res = _http_json(
            f"{ANGEL_BASE_URL}/rest/secure/angelbroking/historical/v1/getCandleData",
            method="POST",
            payload=payload,
            headers=_base_headers(self.creds.get("ANGEL_API_KEY", ""), self.jwt_token),
        )
        if res.get("status") and isinstance(res.get("data"), list):
            return _candles_to_ohlcv(res["data"])
        return pd.DataFrame()

    def fetch_ltp(self, yf_ticker: str) -> Optional[float]:
        """Fetch live Last Traded Price for one ticker (read-only)."""
        if not self.jwt_token:
            return None
        resolved = self.resolve_symbol(yf_ticker)
        if not resolved:
            return None
        exchange, tradingsymbol, token = resolved
        payload = {
            "exchange": exchange,
            "tradingsymbol": tradingsymbol,
            "symboltoken": token,
        }
        res = _http_json(
            f"{ANGEL_BASE_URL}/rest/secure/angelbroking/order/v1/getLtpData",
            method="POST",
            payload=payload,
            headers=_base_headers(self.creds.get("ANGEL_API_KEY", ""), self.jwt_token),
        )
        if res.get("status") and isinstance(res.get("data"), dict):
            ltp = res["data"].get("ltp")
            return float(ltp) if ltp is not None else None
        return None


def load_ohlcv_with_fallback(
    tickers: List[str],
    period: str = "2y",
    interval: str = "1d",
    fallback_loader: Optional[Callable[[List[str], str, str], Dict[str, pd.DataFrame]]] = None,
    throttle_sec: float = 0.36,
) -> Tuple[Dict[str, pd.DataFrame], str]:
    """
    Read-only drop-in loader:
      1. If Angel One secrets are configured, fetch OHLCV candles from SmartAPI (<=3 req/s).
      2. Any missing ticker or failure automatically falls back to `fallback_loader` (yfinance).
    Returns: (data_dict, source_label)
    """
    data: Dict[str, pd.DataFrame] = {}
    used_broker = False

    if is_broker_configured():
        client = AngelReadOnlyClient()
        try:
            if client.login():
                for t in tickers:
                    for attempt in range(3):  # 1 initial + max 2 backoff retries
                        try:
                            df = client.fetch_ohlcv(t, period=period, interval=interval)
                            if not df.empty and len(df) >= 60:
                                data[t.upper().strip()] = df
                                used_broker = True
                                break
                        except Exception:
                            pass
                        if attempt < 2:
                            time.sleep(0.6 * (2 ** attempt))  # 0.6s, then 1.2s
                    if throttle_sec > 0:
                        time.sleep(throttle_sec)
        except Exception:
            pass
        finally:
            client.logout()

    missing = [t for t in tickers if t.upper().strip() not in data]
    if missing and fallback_loader is not None:
        try:
            fb_data = fallback_loader(missing, period, interval)
            if isinstance(fb_data, dict):
                for k, v in fb_data.items():
                    if k not in data and v is not None and not v.empty:
                        data[k] = v
        except Exception:
            pass

    if used_broker and not missing:
        return data, "Angel One SmartAPI (Live)"
    if used_broker:
        return data, "Angel One SmartAPI + yfinance Fallback"
    return data, "yfinance (Default)"
