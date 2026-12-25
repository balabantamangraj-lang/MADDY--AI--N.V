"""
journal_sync.py — Permanent Cloud Backup & Real-Life Auto-GTT (SL/Target) Engine for Maddy AI.
Uses GitHub REST API (zero extra packages!) when GITHUB_TOKEN + GITHUB_REPO are set.
Falls back cleanly to local SQLite + CSV Download/Restore when secrets are not set.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
import pandas as pd

from risk import RiskConfig, update_chandelier_stop
from scanner import add_indicators

try:
    import streamlit as st
    _HAS_STREAMLIT = True
except ImportError:
    _HAS_STREAMLIT = False


JOURNAL_REPO_PATH = "paper_trades_journal.csv"
SIGNALS_REPO_PATH = "daily_signals_log.csv"
ACTIVITY_REPO_PATH = "activity_log.csv"
LOCAL_ACTIVITY_PATH = "maddy_activity_log.csv"
ROUND_TRIP_COST_PCT = 0.0015  # 0.15% brokerage + STT + slippage
IST = timezone(timedelta(hours=5, minutes=30))

def compute_indian_delivery_bill(
    entry_price: float,
    exit_price: float,
    qty: float,
    is_nse: bool = True,
) -> Dict[str, float]:
    """Single source of truth for realistic Indian Equity Delivery Contract Note charges (Brokerage Rs 0 + Govt taxes + CDSL DP)."""
    buy_val = float(entry_price) * float(qty)
    sell_val = float(exit_price) * float(qty)
    turnover = buy_val + sell_val
    gross_pnl = (float(exit_price) - float(entry_price)) * float(qty)

    if is_nse:
        brokerage = 0.0
        stt = turnover * 0.001           # 0.1% on Buy + 0.1% on Sell
        stamp_duty = buy_val * 0.00015   # 0.015% on Buy
        exchange_fee = turnover * 0.0000297  # Updated NSE delivery txn fee (0.00297%)
        sebi_fee = turnover * 0.000001
        gst = (brokerage + exchange_fee + sebi_fee) * 0.18
        dp_charge = 15.93 if sell_val > 0 else 0.0  # Standard CDSL DP incl. GST
    else:
        brokerage = buy_val * 0.0015
        stt = 0.0
        stamp_duty = 0.0
        exchange_fee = 0.0
        sebi_fee = 0.0
        gst = 0.0
        dp_charge = 0.0

    other_govt = stamp_duty + exchange_fee + sebi_fee + gst
    total_charges = brokerage + stt + other_govt + dp_charge
    net_in_hand = gross_pnl - total_charges
    net_pct = ((net_in_hand / buy_val) * 100.0) if buy_val > 0 else 0.0
    return {
        "buy_val": round(buy_val, 2),
        "sell_val": round(sell_val, 2),
        "gross_pnl": round(gross_pnl, 2),
        "brokerage": round(brokerage, 2),
        "stt": round(stt, 2),
        "other_govt": round(other_govt, 2),
        "dp_charge": round(dp_charge, 2),
        "total_charges": round(total_charges, 2),
        "net_in_hand": round(net_in_hand, 2),
        "net_pct": round(net_pct, 2),
    }



def _get_secret(key: str) -> str:
    if _HAS_STREAMLIT:
        try:
            if key in st.secrets:
                return str(st.secrets[key]).strip()
        except Exception:
            pass
    return os.environ.get(key, "").strip()


def is_cloud_sync_configured() -> bool:
    return bool(_get_secret("GITHUB_TOKEN") and _get_secret("GITHUB_REPO"))


def push_journal_to_github(df: pd.DataFrame, commit_msg: str = "Sync Maddy AI paper trading journal") -> Tuple[bool, str]:
    """Save paper_trades_journal.csv to the user's GitHub repo so trades survive Streamlit reboots."""
    token = _get_secret("GITHUB_TOKEN")
    repo = _get_secret("GITHUB_REPO")
    if not token or not repo:
        return False, "Add GITHUB_TOKEN and GITHUB_REPO in Streamlit Secrets for auto cloud backup."

    api_url = f"https://api.github.com/repos/{repo}/contents/{JOURNAL_REPO_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "MaddyAI-Terminal",
    }

    # Check if file already exists to get its SHA
    sha = None
    try:
        req_get = urllib.request.Request(api_url, headers=headers, method="GET")
        with urllib.request.urlopen(req_get, timeout=10) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            sha = meta.get("sha")
    except Exception:
        sha = None

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    payload = {
        "message": commit_msg,
        "content": base64.b64encode(csv_bytes).decode("utf-8"),
    }
    if sha:
        payload["sha"] = sha

    try:
        req_put = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={**headers, "Content-Type": "application/json"},
            method="PUT",
        )
        with urllib.request.urlopen(req_put, timeout=12) as resp:
            if resp.status in (200, 201):
                return True, "Paper trade journal synced to GitHub cloud!"
            return False, f"GitHub sync returned status {resp.status}"
    except Exception as exc:
        return False, f"GitHub sync failed: {exc}"


def pull_journal_from_github() -> Tuple[Optional[pd.DataFrame], str]:
    """Fetch paper_trades_journal.csv from GitHub repo if configured."""
    token = _get_secret("GITHUB_TOKEN")
    repo = _get_secret("GITHUB_REPO")
    if not token or not repo:
        return None, "GitHub cloud sync not configured."

    api_url = f"https://api.github.com/repos/{repo}/contents/{JOURNAL_REPO_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "MaddyAI-Terminal",
    }
    try:
        req = urllib.request.Request(api_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            raw = base64.b64decode(meta["content"]).decode("utf-8")
            df = pd.read_csv(io.StringIO(raw))
            return df, "Restored journal from GitHub cloud!"
    except Exception as exc:
        return None, f"No cloud journal found yet: {exc}"


def check_and_apply_gtt_exits(
    journal_df: pd.DataFrame,
    price_data: Dict[str, pd.DataFrame],
    enable_trailing: bool = True,
) -> Tuple[pd.DataFrame, List[dict]]:
    """
    Real-life Broker GTT (OCO) + Proven +1.0R Breakeven / Chandelier Trailing SL engine for OPEN paper trades:
    - Checks OHLC bars on/after the trade's entry_date.
    - Same-day bar (bar_day == entry_day): checks Close <= SL or Close >= Target.
    - Next trading days (bar_day > entry_day): checks Low <= SL first (conservative), then High >= Target,
      with realistic gap-down/gap-up Open fill when price gaps past the GTT trigger.
    - After each surviving bar, ratchets stop_loss upward via update_chandelier_stop (+1.0R BE + Chandelier Trail).
    - Uses unified compute_indian_delivery_bill() for exact STT + Stamp + GST + Rs 15.93 CDSL DP charges
      and records the actual trading bar date (bar_ts) as exit_date.
    Returns (updated_journal_df, list_of_closed_event_dicts).
    """
    if journal_df is None or journal_df.empty:
        return journal_df, []

    updated = journal_df.copy()
    if "net_pnl_pct" not in updated.columns:
        updated["net_pnl_pct"] = 0.0
    if "result" not in updated.columns:
        updated["result"] = updated["status"].apply(
            lambda s: "OPEN" if str(s).upper() == "OPEN" else "CLOSED"
        )
    closed_events: List[dict] = []
    trail_cfg = RiskConfig()

    for idx, row in updated.iterrows():
        if str(row.get("status", "")).upper() != "OPEN":
            continue

        ticker = str(row.get("ticker", "")).strip()
        df_px = price_data.get(ticker)
        if df_px is None or df_px.empty:
            continue

        try:
            entry_ts = pd.Timestamp(str(row["entry_date"]))
            entry_day = entry_ts.normalize()
            entry_p = float(row["entry_price"])
            sl_p = float(row["stop_loss"])
            tp_p = float(row["target"])
            qty = float(row["qty"])
        except Exception:
            continue

        if sl_p <= 0 or tp_p <= 0 or qty <= 0:
            continue

        # Ensure index is tz-naive DatetimeIndex and enrich ATR14 for Chandelier trail
        px = df_px.copy()
        try:
            px.index = pd.to_datetime(px.index)
            if getattr(px.index, "tz", None) is not None:
                px.index = px.index.tz_localize(None)
            px = add_indicators(px) if "ATR14" not in px.columns else px
        except Exception:
            continue

        init_risk = max(0.01, entry_p - sl_p)
        highest_high = entry_p
        trailed_stage = "INITIAL"
        hit_reason = None
        exit_p = None
        exit_dt_str = None

        for bar_ts, bar in px.iterrows():
            bar_day = bar_ts.normalize()
            if bar_day < entry_day:
                continue

            o_val = float(bar["Open"]) if pd.notna(bar.get("Open")) else float(bar["Close"])
            h_val = float(bar["High"]) if pd.notna(bar.get("High")) else float(bar["Close"])
            l_val = float(bar["Low"]) if pd.notna(bar.get("Low")) else float(bar["Close"])
            c_val = float(bar["Close"])
            atr_val = float(bar["ATR14"]) if pd.notna(bar.get("ATR14")) and float(bar.get("ATR14")) > 0 else (init_risk / 2.0)

            if bar_day == entry_day:
                if c_val <= sl_p:
                    hit_reason = "AUTO SL HIT"
                    exit_p = round(sl_p, 2)
                elif c_val >= tp_p:
                    hit_reason = "AUTO TARGET HIT"
                    exit_p = round(tp_p, 2)
            else:
                if l_val <= sl_p:
                    hit_reason = "AUTO TRAIL SL HIT" if trailed_stage != "INITIAL" else "AUTO SL HIT"
                    exit_p = round(min(o_val, sl_p) if o_val < sl_p else sl_p, 2)
                elif h_val >= tp_p:
                    hit_reason = "AUTO TARGET HIT"
                    exit_p = round(max(o_val, tp_p) if o_val > tp_p else tp_p, 2)

            if hit_reason is not None:
                # Record actual bar date (NSE close 15:30 IST) rather than bot run time
                exit_dt_str = bar_ts.strftime("%Y-%m-%d 15:30")
                break

            # End-of-bar Trailing SL ratchet (strictly causal: applies to NEXT day's bars)
            if enable_trailing and bar_day > entry_day:
                highest_high = max(highest_high, h_val)
                new_sl, stage = update_chandelier_stop(
                    entry_price=entry_p,
                    current_sl=sl_p,
                    highest_high=highest_high,
                    atr_now=atr_val,
                    init_risk=init_risk,
                    config=trail_cfg,
                )
                if new_sl > sl_p:
                    sl_p = new_sl
                    trailed_stage = stage
                    updated.at[idx, "stop_loss"] = round(sl_p, 2)

        if hit_reason is not None and exit_p is not None:
            bill = compute_indian_delivery_bill(
                entry_price=entry_p,
                exit_price=exit_p,
                qty=qty,
                is_nse=ticker.endswith(".NS"),
            )
            pnl = bill["net_in_hand"]
            net_pnl_pct = bill["net_pct"]
            res_lbl = "WIN" if pnl > 0 else "LOSS"
            orig_setup = str(row.get("setup", "") or "").strip()
            new_setup = f"{orig_setup} · {hit_reason}" if orig_setup else hit_reason

            updated.at[idx, "status"] = "CLOSED"
            updated.at[idx, "exit_date"] = exit_dt_str
            updated.at[idx, "exit_price"] = exit_p
            updated.at[idx, "realized_pnl"] = pnl
            updated.at[idx, "net_pnl_pct"] = net_pnl_pct
            updated.at[idx, "result"] = res_lbl
            updated.at[idx, "setup"] = new_setup

            closed_events.append(
                {
                    "id": row.get("id"),
                    "ticker": ticker,
                    "sector": str(row.get("sector", "")),
                    "entry_price": entry_p,
                    "exit_price": exit_p,
                    "stop_loss": sl_p,
                    "target": tp_p,
                    "qty": qty,
                    "realized_pnl": pnl,
                    "net_pnl_pct": net_pnl_pct,
                    "total_charges": bill["total_charges"],
                    "result": res_lbl,
                    "reason": hit_reason,
                    "exit_date": exit_dt_str,
                }
            )

    return updated, closed_events


def append_signals_to_github(new_signals_df: pd.DataFrame) -> Tuple[bool, str]:
    """Append daily READY scanner signals to daily_signals_log.csv on GitHub (deduplicated by Date+Ticker)."""
    if new_signals_df is None or new_signals_df.empty:
        return False, "No signals to log."
    token = _get_secret("GITHUB_TOKEN")
    repo = _get_secret("GITHUB_REPO")
    if not token or not repo:
        return False, "GitHub cloud sync not configured."

    api_url = f"https://api.github.com/repos/{repo}/contents/{SIGNALS_REPO_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "MaddyAI-Terminal",
    }

    sha = None
    existing_df = pd.DataFrame()
    try:
        req_get = urllib.request.Request(api_url, headers=headers, method="GET")
        with urllib.request.urlopen(req_get, timeout=10) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            sha = meta.get("sha")
            raw = base64.b64decode(meta["content"]).decode("utf-8")
            existing_df = pd.read_csv(io.StringIO(raw))
    except Exception:
        sha = None

    combined = pd.concat([existing_df, new_signals_df], ignore_index=True)
    if {"Date", "Ticker"}.issubset(combined.columns):
        combined = combined.drop_duplicates(subset=["Date", "Ticker"], keep="last")

    csv_bytes = combined.to_csv(index=False).encode("utf-8")
    payload = {
        "message": f"Log {len(new_signals_df)} Maddy AI daily signal(s)",
        "content": base64.b64encode(csv_bytes).decode("utf-8"),
    }
    if sha:
        payload["sha"] = sha

    try:
        req_put = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={**headers, "Content-Type": "application/json"},
            method="PUT",
        )
        with urllib.request.urlopen(req_put, timeout=12) as resp:
            if resp.status in (200, 201):
                return True, f"Logged {len(new_signals_df)} signal(s) to {SIGNALS_REPO_PATH}!"
            return False, f"GitHub signals log returned status {resp.status}"
    except Exception as exc:
        return False, f"GitHub signals log failed: {exc}"


def _github_get_csv(repo_path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    token = _get_secret("GITHUB_TOKEN")
    repo = _get_secret("GITHUB_REPO")
    if not token or not repo:
        return None, None
    api_url = f"https://api.github.com/repos/{repo}/contents/{repo_path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "MaddyAI-Terminal",
    }
    try:
        req = urllib.request.Request(api_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            raw = base64.b64decode(meta["content"]).decode("utf-8")
            return pd.read_csv(io.StringIO(raw)), meta.get("sha")
    except Exception:
        return None, None


def log_activity(
    event_type: str,
    ticker: str = "-",
    details: str = "",
    source: str = "APP",
) -> Tuple[bool, str]:
    """Record every Maddy AI event locally and sync to activity_log.csv on GitHub Cloud."""
    ts_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    new_row = pd.DataFrame(
        [
            {
                "Timestamp_IST": ts_ist,
                "Source": source,
                "Event": event_type,
                "Ticker": ticker,
                "Details": details,
            }
        ]
    )

    local_df = pd.DataFrame()
    if os.path.exists(LOCAL_ACTIVITY_PATH):
        try:
            local_df = pd.read_csv(LOCAL_ACTIVITY_PATH)
        except Exception:
            local_df = pd.DataFrame()

    cloud_df = None
    sha = None
    if is_cloud_sync_configured():
        cloud_df, sha = _github_get_csv(ACTIVITY_REPO_PATH)

    frames = [df for df in (cloud_df, local_df, new_row) if df is not None and not df.empty]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["Timestamp_IST", "Event", "Ticker", "Details"], keep="last")
    combined = combined.tail(300).reset_index(drop=True)

    try:
        combined.to_csv(LOCAL_ACTIVITY_PATH, index=False)
    except Exception:
        pass

    if not is_cloud_sync_configured():
        return True, "Logged locally."

    token = _get_secret("GITHUB_TOKEN")
    repo = _get_secret("GITHUB_REPO")
    api_url = f"https://api.github.com/repos/{repo}/contents/{ACTIVITY_REPO_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "MaddyAI-Terminal",
        "Content-Type": "application/json",
    }
    payload = {
        "message": f"Log activity: {event_type} ({ticker})",
        "content": base64.b64encode(combined.to_csv(index=False).encode("utf-8")).decode("utf-8"),
    }
    if sha:
        payload["sha"] = sha

    try:
        req_put = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="PUT",
        )
        with urllib.request.urlopen(req_put, timeout=10) as resp:
            if resp.status in (200, 201):
                return True, "Activity synced to GitHub cloud."
            return False, f"GitHub status {resp.status}"
    except Exception as exc:
        return False, f"Activity cloud sync skipped: {exc}"


def fetch_activity_log(limit: int = 40) -> pd.DataFrame:
    """Return latest activity rows from GitHub Cloud (or local fallback), newest first."""
    df = None
    if is_cloud_sync_configured():
        df, _ = _github_get_csv(ACTIVITY_REPO_PATH)
    if (df is None or df.empty) and os.path.exists(LOCAL_ACTIVITY_PATH):
        try:
            df = pd.read_csv(LOCAL_ACTIVITY_PATH)
        except Exception:
            df = None
    if df is None or df.empty:
        return pd.DataFrame(columns=["Timestamp_IST", "Source", "Event", "Ticker", "Details"])
    return df.iloc[::-1].head(limit).reset_index(drop=True)
