"""
ai_analyst.py — Built-in Gemini AI Co-Pilot ("Ask Maddy AI") for Maddy AI Terminal.
Uses pure Python urllib + official Gemini REST API (zero extra pip packages needed!).
Reads live MMI, Regime, Scan signals, Open/Closed Paper Trades, and News headlines,
and responds in Balabanta's preferred honest, concise Hinglish quant style.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

try:
    import streamlit as st
    _HAS_STREAMLIT = True
except ImportError:
    _HAS_STREAMLIT = False


IST = timezone(timedelta(hours=5, minutes=30))

MADDY_SYSTEM_PROMPT = """Tu Maddy AI ka built-in Personal Quant Co-Pilot hai — Indian retail swing trader ke liye.

TERI PERSONALITY & STYLE (STRICT):
- Hamesha simple, natural Hinglish (Roman Hindi + English) mein jawab de.
- 100% honest aur practical quant dost ki tarah baat kar — kabhi jhoothe profit sapne, hype, ya over-promising mat kar.
- Jawab chhota, clear, aur phone-screen friendly rakh (bullet points + exact ₹/% numbers use kar, faltu lambi kahani mat likh).
- Hamesha user ke live Maddy AI data (jo context mein diya gaya hai) ko padh kar exact numbers ke saath jawab de.

USER KE EXACT RISK RULES:
- 1% max risk per trade (ATR-based Stop-Loss & 2.2:1 Reward-to-Risk).
- Max 5% Portfolio Heat (agar heat 4.5%+ ho ya 5 open positions hon to naye buy se mana kar).
- Max 30% Sector Cap (same sector mein double-triple concentration se roko).
- Auto-GTT discipline: jab tak SL ya Target hit na ho (ya Nifty Bearish na ho), dar ke maare manual close mat bolna.
- Overheated market warning: jab MMI >= 75-80 (Extreme Greed) ho, to naye breakouts chase karne se mana kar.
- Jab user puche "SL kyun hit hua?" ya "Gold / stock kyun upar-neeche gaya?", to live news/search aur technical context dono mila kar crisp, honest reason bata.
"""


def _get_gemini_key() -> str:
    if _HAS_STREAMLIT:
        try:
            if "GEMINI_API_KEY" in st.secrets:
                return str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


def is_ai_configured() -> bool:
    return bool(_get_gemini_key())


def build_live_context(
    market_mode: str,
    curr: str,
    regime: Dict[str, Any],
    mood: Dict[str, Any],
    scan_df: pd.DataFrame,
    paper_df: pd.DataFrame,
    latest_prices: Dict[str, float],
    capital: float,
    port_heat_pct: float,
    sector_exp: Dict[str, float],
    news_items: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Compile a compact, high-signal live snapshot of the entire Maddy AI terminal for Gemini."""
    now_ist = datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST")
    br = mood.get("breadth", {})

    lines: List[str] = [
        f"CURRENT TIME (IST): {now_ist}",
        f"MARKET MODE: {market_mode} | CAPITAL: {curr}{capital:,.0f}",
        f"MACRO REGIME: {regime.get('label', 'N/A')} | Benchmark Close: {regime.get('close', 0):,.2f} | EMA20: {regime.get('ema20', 0):,.2f} | EMA50: {regime.get('ema50', 0):,.2f}",
        f"MARKET MOOD INDEX (MMI): {mood.get('score', 50)}/100 ({mood.get('zone', 'N/A')}) | Breadth Above EMA50: {br.get('above_ema50', 0)}/{br.get('total', 0)} ({br.get('pct_ema50', 0)}%) | Tip: {mood.get('tip', '')}",
        f"PORTFOLIO HEAT: {port_heat_pct:.2f}% / 5.0%",
    ]

    if sector_exp:
        sec_str = ", ".join(f"{k}: {v*100:.1f}%" for k, v in sorted(sector_exp.items(), key=lambda x: x[1], reverse=True))
        lines.append(f"SECTOR EXPOSURE (Max 30%): {sec_str}")

    # Open & Closed Paper Trades
    if paper_df is not None and not paper_df.empty:
        open_df = paper_df[paper_df["status"].astype(str).str.upper() == "OPEN"]
        closed_df = paper_df[paper_df["status"].astype(str).str.upper() == "CLOSED"]

        lines.append(f"\nOPEN PAPER POSITIONS ({len(open_df)}):")
        if open_df.empty:
            lines.append("- None")
        else:
            for _, r in open_df.iterrows():
                t = str(r["ticker"])
                ep = float(r["entry_price"])
                ltp = float(latest_prices.get(t, ep))
                qty = float(r["qty"])
                pnl = (ltp - ep) * qty
                pct = ((ltp - ep) / ep * 100.0) if ep > 0 else 0.0
                lines.append(
                    f"- {t} ({r.get('sector','')}) | Qty {qty} | Entry {curr}{ep:,.2f} | LTP {curr}{ltp:,.2f} | "
                    f"SL {curr}{float(r['stop_loss']):,.2f} | TP {curr}{float(r['target']):,.2f} | P&L {curr}{pnl:+,.2f} ({pct:+.2f}%) | Entered {r.get('entry_date','')}"
                )

        lines.append(f"\nRECENT CLOSED PAPER TRADES ({len(closed_df)}):")
        if closed_df.empty:
            lines.append("- None")
        else:
            for _, r in closed_df.head(6).iterrows():
                lines.append(
                    f"- {r['ticker']} ({r.get('sector','')}) | Result: {r.get('result', 'CLOSED')} | "
                    f"Entry {curr}{float(r['entry_price']):,.2f} -> Exit {curr}{float(r.get('exit_price') or 0):,.2f} | "
                    f"Net P&L: {curr}{float(r.get('realized_pnl') or 0):+,.2f} ({float(r.get('net_pnl_pct') or 0):+.2f}%) | "
                    f"Setup/Reason: {r.get('setup','')} | Exit Date: {r.get('exit_date','')}"
                )

    # Top READY & Watchlist Signals
    if scan_df is not None and not scan_df.empty:
        ready = scan_df[scan_df["Status"] == "READY"]
        lines.append(f"\nLIVE SCANNER READY SIGNALS ({len(ready)}):")
        if ready.empty:
            lines.append("- None READY right now")
        else:
            for _, r in ready.head(6).iterrows():
                lines.append(
                    f"- {r['Ticker']} ({r['Sector']}) | Score {r['Score']}/100 | Entry {curr}{float(r['Entry']):,.2f} | "
                    f"SL {curr}{float(r['StopLoss']):,.2f} | TP {curr}{float(r['Target']):,.2f} | Setup: {r['Setup']}"
                )

        # Also include GOLDBEES.NS / GC=F status if present
        gold_rows = scan_df[scan_df["Ticker"].isin(["GOLDBEES.NS", "SILVERBEES.NS", "GC=F", "GLD"])]
        if not gold_rows.empty:
            lines.append("\nGOLD / METALS STATUS IN WATCHLIST:")
            for _, r in gold_rows.iterrows():
                lines.append(
                    f"- {r['Ticker']} | Status: {r['Status']} | Score {r['Score']}/100 | RSI {r.get('RSI14',0)} | RS {r.get('RS_vs_Bench',0):+.2f}% | Setup: {r['Setup']}"
                )

    # Latest News Headlines
    if news_items:
        lines.append("\nLATEST MARKET NEWS HEADLINES:")
        for it in news_items[:6]:
            lines.append(f"- [{it.get('tag','UPDATE')}] {it.get('title','')} ({it.get('publisher','')}, {it.get('date','')})")

    return "\n".join(lines)


def _call_gemini_rest(
    api_key: str,
    model: str,
    user_prompt: str,
    context_text: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    use_google_search: bool = True,
) -> Tuple[bool, str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    contents: List[Dict[str, Any]] = []
    # Include up to last 4 turns of chat history for conversational continuity
    if chat_history:
        for turn in chat_history[-4:]:
            role = "user" if turn.get("role") == "user" else "model"
            txt = str(turn.get("content", "")).strip()
            if txt:
                contents.append({"role": role, "parts": [{"text": txt}]})

    full_user_msg = (
        f"=== MADDY AI LIVE TERMINAL SNAPSHOT ===\n{context_text}\n"
        f"=== END SNAPSHOT ===\n\n"
        f"User ka sawaal: {user_prompt}"
    )
    contents.append({"role": "user", "parts": [{"text": full_user_msg}]})

    payload: Dict[str, Any] = {
        "system_instruction": {"parts": [{"text": MADDY_SYSTEM_PROMPT}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 900,
        },
    }
    if use_google_search:
        payload["tools"] = [{"google_search": {}}]

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cands = data.get("candidates") or []
        if not cands:
            return False, "Gemini ne koi response nahi bheja."
        parts = cands[0].get("content", {}).get("parts") or []
        reply = "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()
        if not reply:
            return False, "Empty response from Gemini."
        return True, reply
    except urllib.error.HTTPError as he:
        err_body = ""
        try:
            err_body = he.read().decode("utf-8")[:220]
        except Exception:
            pass
        return False, f"HTTP {he.code}: {err_body}"
    except Exception as exc:
        return False, str(exc)


def _discover_flash_models(api_key: str) -> List[str]:
    """Auto-discover live available Gemini Flash models for this API key (future-proof against deprecations)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    discovered: List[str] = []
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for m in data.get("models") or []:
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(m.get("name", "")).replace("models/", "").strip()
            low = name.lower()
            if "gemini" in low and "flash" in low and "image" not in low and "audio" not in low and "tts" not in low:
                discovered.append(name)
        # Prefer newest version numbers first (e.g. 3.x before 2.5)
        discovered.sort(reverse=True)
    except Exception:
        pass
    return discovered


def ask_maddy_ai(
    user_prompt: str,
    context_text: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[bool, str]:
    """Ask Gemini (auto-discovers live models + live Google Search grounding + safe fallback)."""
    api_key = _get_gemini_key()
    if not api_key:
        return False, "GEMINI_API_KEY Streamlit Secrets mein add nahi hai."

    # Build deduplicated candidate list: live discovered models + known latest Flash models
    candidates: List[str] = []
    for m in _discover_flash_models(api_key) + ["gemini-3.0-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite"]:
        if m not in candidates:
            candidates.append(m)

    attempts: List[Tuple[str, bool]] = []
    for m in candidates[:4]:
        attempts.append((m, True))
        attempts.append((m, False))

    last_err = ""
    for model, use_search in attempts:
        ok, res = _call_gemini_rest(
            api_key=api_key,
            model=model,
            user_prompt=user_prompt,
            context_text=context_text,
            chat_history=chat_history,
            use_google_search=use_search,
        )
        if ok:
            return True, res
        last_err = res
        if any(code in last_err for code in ("HTTP 401", "HTTP 403", "HTTP 429")):
            break

    return False, f"AI call failed ({last_err}). Apni GEMINI_API_KEY check karo ya 1 minute baad try karo."