"""
news_brain.py — Optional LLM News Brain & Theme-Based Stock Radar for Maddy AI v2.0.

Architecture (Strict 3-Step Safety Flow):
  1. AI News Brain: Reads real headlines (macro, RBI, Budget, global, sector, stock)
     and extracts meaning (not naive keyword matching).
  2. Theme-Based Stock Radar: Maps positive/risk news themes to liquid watchlist stocks.
  3. Quant Filter (Final Judge): Cross-checks every radar stock against Maddy AI's
     strict quant scan (Status, Score, RS_vs_Nifty). NEVER overrides SL, TP, or Risk Gate.

Reuses ai_analyst.py (supports free-tier GROQ_API_KEY or GEMINI_API_KEY).
Gracefully falls back with zero errors if no API key is configured.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from ai_analyst import ask_maddy_ai, is_ai_configured


def _extract_json_block(raw_text: str) -> Optional[Dict[str, Any]]:
    """Safely extract a JSON object from raw LLM output (handles ```json fences)."""
    if not raw_text:
        return None
    txt = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        txt = fence.group(1).strip()
    else:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end > start:
            txt = txt[start : end + 1]
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _build_news_context(
    news_items: List[Dict[str, str]],
    open_tickers: List[str],
    scan_df: pd.DataFrame,
    market_mode: str,
    mmi_score: float,
    regime_label: str,
) -> str:
    lines = [
        f"Market Mode: {market_mode}",
        f"Regime: {regime_label} | MMI: {mmi_score:.0f}/100",
        f"Open Paper Positions: {', '.join(open_tickers) if open_tickers else 'None'}",
        "",
        "Recent Headlines:",
    ]
    for idx, item in enumerate((news_items or [])[:18], start=1):
        title = str(item.get("title", "")).strip()
        src = str(item.get("source", "")).strip()
        pub = str(item.get("published", "")).strip()
        if title:
            lines.append(f"{idx}. {title} ({src} {pub})".strip())

    if scan_df is not None and not scan_df.empty:
        lines.append("")
        lines.append("Liquid Watchlist Universe (Ticker | Sector | Status | Score | RS%):")
        cols = scan_df.columns
        for _, r in scan_df.head(55).iterrows():
            t = str(r.get("Ticker", ""))
            sec = str(r.get("Sector", ""))
            st_lbl = str(r.get("Status", ""))
            sc = r.get("Score", 0)
            rs_col = "RS_vs_Nifty" if "RS_vs_Nifty" in cols else ("RS_20D%" if "RS_20D%" in cols else None)
            rs_val = f"{float(r.get(rs_col, 0.0)):+.1f}%" if rs_col else "N/A"
            lines.append(f"- {t} | {sec} | {st_lbl} | {sc} | {rs_val}")

    return "\n".join(lines)


def _enrich_radar_with_quant(
    radar_items: List[Dict[str, Any]],
    scan_df: pd.DataFrame,
) -> pd.DataFrame:
    """Step 3 Safety Gate: Cross-check every AI News Radar stock against Maddy AI Quant scan."""
    if not radar_items:
        return pd.DataFrame()

    lookup: Dict[str, dict] = {}
    if scan_df is not None and not scan_df.empty and "Ticker" in scan_df.columns:
        for _, r in scan_df.iterrows():
            lookup[str(r["Ticker"]).strip().upper()] = r.to_dict()

    rows = []
    for item in radar_items:
        if not isinstance(item, dict):
            continue
        ticker = str(item.get("ticker", "")).strip().upper()
        if not ticker:
            continue
        bias = str(item.get("bias", "WATCH")).strip().upper()
        reason = str(item.get("reason", "")).strip()

        q = lookup.get(ticker)
        if q is None:
            rows.append(
                {
                    "Ticker": ticker,
                    "News Bias": bias,
                    "Quant Status": "EXTERNAL",
                    "Score": "-",
                    "RS%": "-",
                    "Final Verdict": "⚠️ Outside Watchlist — Check Liquidity",
                    "Why (News)": reason,
                }
            )
            continue

        q_status = str(q.get("Status", "WATCH")).strip()
        q_score = q.get("Score", "-")
        rs_raw = q.get("RS_vs_Nifty", q.get("RS_20D%", None))
        rs_str = f"{float(rs_raw):+.1f}%" if rs_raw is not None else "N/A"

        if bias in ("CAUTION", "AVOID", "BEARISH", "NEGATIVE"):
            verdict = "🛑 Avoid Fresh Entry (News Risk)"
        elif q_status.upper() == "READY":
            verdict = "✅ Quant READY (Check Risk Gate)"
        elif "AVOID" in q_status.upper():
            verdict = "⚠️ Good News, Weak Chart — Skip"
        else:
            verdict = "🟡 News Positive · Wait for Quant Setup"

        rows.append(
            {
                "Ticker": str(q.get("Ticker", ticker)),
                "News Bias": bias,
                "Quant Status": q_status,
                "Score": q_score,
                "RS%": rs_str,
                "Final Verdict": verdict,
                "Why (News)": reason,
            }
        )
    return pd.DataFrame(rows)


def analyze_news_and_build_radar(
    news_items: List[Dict[str, str]],
    open_tickers: List[str],
    scan_df: pd.DataFrame,
    market_mode: str = "India (NSE)",
    mmi_score: float = 50.0,
    regime_label: str = "NEUTRAL",
) -> Dict[str, Any]:
    """Run LLM News Brain + Theme-Based Stock Radar (read-only advisor)."""
    if not is_ai_configured():
        return {
            "ok": False,
            "fallback": True,
            "error": "No AI key configured (add GEMINI_API_KEY or GROQ_API_KEY in Secrets).",
        }
    if not news_items:
        return {
            "ok": False,
            "fallback": True,
            "error": "No fresh headlines fetched to analyze.",
        }

    ctx = _build_news_context(news_items, open_tickers, scan_df, market_mode, mmi_score, regime_label)
    prompt = (
        "You are Maddy AI's disciplined News Brain & Research Radar. "
        "Analyze ONLY the headlines and watchlist provided in context. "
        "Use respectful, clear Hinglish (use 'aap', never 'tum'/'tu'). "
        "Ignore hype and distinguish temporary noise from real business/macro risk. "
        "NEVER recommend bypassing stop-loss or blindly buying on good news.\n\n"
        "Return ONLY valid JSON (no extra commentary) with this exact schema:\n"
        "{\n"
        '  "overall_mood": "BULLISH | CAUTIOUS | BEARISH | MIXED",\n'
        '  "mood_reason": "1-2 short Hinglish sentences explaining why",\n'
        '  "key_risks": ["short Hinglish risk 1", "short Hinglish risk 2"],\n'
        '  "upcoming_catalysts": ["short Hinglish upcoming event/catalyst 1"],\n'
        '  "sector_impact": [{"sector": "SectorName", "bias": "POSITIVE | NEGATIVE | NEUTRAL", "why": "short Hinglish reason"}],\n'
        '  "stock_radar": [{"ticker": "EXACT_WATCHLIST_TICKER", "bias": "BULLISH | CAUTION | AVOID", "reason": "short Hinglish reason linking news to stock"}],\n'
        '  "open_trade_alerts": [{"ticker": "OPEN_TICKER", "risk": "LOW | MEDIUM | HIGH", "note": "short Hinglish note"}],\n'
        '  "action_plan": "1-2 line calm Hinglish suggestion respecting SL and Risk Gate"\n'
        "}\n"
        "Keep lists concise (max 5 items in stock_radar, max 4 in sector_impact, max 3 risks/catalysts)."
    )

    ok, raw_resp = ask_maddy_ai(prompt, ctx)
    if not ok:
        return {"ok": False, "fallback": True, "error": raw_resp}

    parsed = _extract_json_block(raw_resp)
    if not parsed:
        return {
            "ok": False,
            "fallback": True,
            "error": "AI response JSON parse nahi hua — dobara try karein.",
            "raw": raw_resp[:500],
        }

    radar_df = _enrich_radar_with_quant(parsed.get("stock_radar", []), scan_df)
    return {
        "ok": True,
        "fallback": False,
        "overall_mood": str(parsed.get("overall_mood", "MIXED")).upper(),
        "mood_reason": str(parsed.get("mood_reason", "")),
        "key_risks": [str(x) for x in (parsed.get("key_risks") or [])[:4]],
        "upcoming_catalysts": [str(x) for x in (parsed.get("upcoming_catalysts") or [])[:4]],
        "sector_impact": list((parsed.get("sector_impact") or [])[:5]),
        "open_trade_alerts": list((parsed.get("open_trade_alerts") or [])[:6]),
        "action_plan": str(parsed.get("action_plan", "")),
        "radar_df": radar_df,
    }


def format_news_brain_telegram_snippet(result: Dict[str, Any]) -> str:
    """Short 3-5 line Telegram summary for daily_full scan when AI key is configured."""
    if not result or not result.get("ok"):
        return ""
    mood = result.get("overall_mood", "MIXED")
    reason = str(result.get("mood_reason", "")).strip()
    action = str(result.get("action_plan", "")).strip()
    radar_df = result.get("radar_df")
    lines = [
        f"🧠 AI NEWS BRAIN: {mood}",
        f"{reason}" if reason else "",
    ]
    if isinstance(radar_df, pd.DataFrame) and not radar_df.empty:
        top_r = radar_df.head(3)
        r_bits = [f"{r['Ticker']} ({r['News Bias']} -> {r['Quant Status']})" for _, r in top_r.iterrows()]
        lines.append("📡 Radar: " + " | ".join(r_bits))
    if action:
        lines.append(f"💡 Note: {action}")
    return "\n".join(x for x in lines if x)
