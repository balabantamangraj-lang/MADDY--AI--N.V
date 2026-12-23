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


def _get_groq_key() -> str:
    if _HAS_STREAMLIT:
        try:
            if "GROQ_API_KEY" in st.secrets:
                return str(st.secrets["GROQ_API_KEY"]).strip()
        except Exception:
            pass
    return os.environ.get("GROQ_API_KEY", "").strip()


def is_ai_configured() -> bool:
    return bool(_get_groq_key() or _get_gemini_key())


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
    """Auto-discover live stable Gemini Flash models (stable free-tier models first, preview/exp last)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    stable: List[str] = []
    preview: List[str] = []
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
            if "gemini" not in low or "flash" not in low:
                continue
            if any(skip in low for skip in ("image", "audio", "tts", "live", "native", "2.0")):
                continue
            if any(tag in low for tag in ("exp", "preview", "thinking")):
                preview.append(name)
            else:
                stable.append(name)
        stable.sort(reverse=True)
        preview.sort(reverse=True)
    except Exception:
        pass
    return stable + preview



def _call_groq_rest(
    api_key: str,
    user_prompt: str,
    context_text: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[bool, str]:
    """Call Groq OpenAI-compatible REST API (100% free tier, ultra-fast Llama 3.3 70B)."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    messages: List[Dict[str, str]] = [{"role": "system", "content": MADDY_SYSTEM_PROMPT}]
    if chat_history:
        for turn in chat_history[-4:]:
            r = "user" if turn.get("role") == "user" else "assistant"
            txt = str(turn.get("content", "")).strip()
            if txt:
                messages.append({"role": r, "content": txt})

    full_user_msg = (
        f"=== MADDY AI LIVE TERMINAL SNAPSHOT ===\n{context_text}\n"
        f"=== END SNAPSHOT ===\n\n"
        f"User ka sawaal: {user_prompt}"
    )
    messages.append({"role": "user", "content": full_user_msg})

    # Auto-discover live available Groq chat models (future-proof against deprecations!)
    groq_models: List[str] = []
    try:
        m_req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "MaddyAI-Terminal/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(m_req, timeout=10) as m_resp:
            m_data = json.loads(m_resp.read().decode("utf-8"))
        preferred_order = []
        other_chat = []
        for m_obj in m_data.get("data") or []:
            mid = str(m_obj.get("id", "")).strip()
            low = mid.lower()
            if not mid:
                continue
            if any(skip in low for skip in ("whisper", "tts", "guard", "safeguard", "prompt-guard", "playai", "orpheus", "audio", "embed")):
                continue
            if any(good in low for good in ("llama-4", "llama-3.3", "qwen", "gpt-oss", "kimi", "deepseek")):
                preferred_order.append(mid)
            else:
                other_chat.append(mid)
        preferred_order.sort(reverse=True)
        groq_models = preferred_order + other_chat
    except Exception:
        pass

    for fallback_m in ("llama-3.3-70b-versatile", "meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-120b"):
        if fallback_m not in groq_models:
            groq_models.append(fallback_m)

    last_err = ""
    for model in groq_models[:6]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 900,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "MaddyAI-Terminal/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if choices:
                reply = str(choices[0].get("message", {}).get("content", "")).strip()
                if reply:
                    return True, reply
        except urllib.error.HTTPError as he:
            err_body = ""
            try:
                err_body = he.read().decode("utf-8")[:220]
            except Exception:
                pass
            last_err = f"Groq HTTP {he.code}: {err_body}"
            if he.code in (401, 403):
                break
        except Exception as exc:
            last_err = str(exc)
    return False, last_err


def ask_maddy_ai(
    user_prompt: str,
    context_text: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[bool, str]:
    """Ask Maddy AI using Groq Free API (if configured) or Gemini Free API."""
    groq_key = _get_groq_key()
    if groq_key:
        ok_g, res_g = _call_groq_rest(groq_key, user_prompt, context_text, chat_history)
        if ok_g:
            return True, res_g
        if not _get_gemini_key():
            return False, f"Groq AI error ({res_g})."

    api_key = _get_gemini_key()
    if not api_key:
        return False, "Streamlit Secrets mein GROQ_API_KEY (ya GEMINI_API_KEY) add karo."

    # Stable free-tier models FIRST (without paid/0-quota search grounding tool), then discovered fallbacks
    preferred = [
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-3.0-flash",
        "gemini-flash-latest",
    ]
    candidates: List[str] = []
    for m in preferred + _discover_flash_models(api_key):
        if m not in candidates:
            candidates.append(m)

    last_err = ""
    for model in candidates[:6]:
        ok, res = _call_gemini_rest(
            api_key=api_key,
            model=model,
            user_prompt=user_prompt,
            context_text=context_text,
            chat_history=chat_history,
            use_google_search=False,
        )
        if ok:
            return True, res
        last_err = res
        # Only stop early if API key itself is invalid (401/403); keep trying other models on 404/429!
        if any(code in last_err for code in ("HTTP 401", "HTTP 403")):
            break

    return (
        False,
        f"AI quota/model limit ({last_err}). Agar Google AI Studio pe free quota 0 dikha raha ho, to 1 min baad try karo ya naya AI Studio project key banao.",
    )
