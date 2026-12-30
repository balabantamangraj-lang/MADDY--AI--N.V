"""
ai_coach.py — Lightweight Signal Reasoning Card & Weekly Post-Trade Review
Plug-and-play module for Maddy AI (Swing) and Maddy Intraday AI.

Design rules:
1. Core math (Entry, SL, TP, Qty, Charges, RVOL, Gap%) stays 100% deterministic.
2. Optional Gemini API call (free tier, stdlib urllib — zero extra pip packages).
3. Reads GEMINI_API_KEY from env vars first, with safe Streamlit st.secrets fallback.
4. Automatic deterministic fallback if GEMINI_API_KEY is missing, times out, or fails.
5. Anti-overfitting guardrail: refuses to suggest live rule edits when closed trades < 20.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Optional

API_TIMEOUT_SEC = 12
MIN_SAMPLE_FOR_RULE_TEST = 20


def _get_secret(key: str, default: str = "") -> str:
    """Read secret from environment first, then fall back safely to Streamlit st.secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st  # Optional dependency (absent in plain CLI/GitHub Actions)

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def _get_model_name() -> str:
    return _get_secret("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash"


def _call_gemini(prompt: str, max_tokens: int = 400) -> Optional[str]:
    """Calls Gemini REST API using stdlib urllib. Returns None on any error."""
    api_key = _get_secret("GEMINI_API_KEY")
    if not api_key:
        return None

    model_name = _get_model_name()
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": max_tokens,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=API_TIMEOUT_SEC) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts).strip()
        return text or None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError):
        return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _deterministic_signal_note(signal: Dict[str, Any], mode: str) -> str:
    """Fallback 2-line reasoning strictly grounded in input numbers."""
    symbol = signal.get("symbol", "UNKNOWN")
    sector = signal.get("sector", "General")
    mmi = signal.get("mmi")
    risk_pct = _safe_float(signal.get("risk_pct"))
    sector_exposure = _safe_float(signal.get("sector_exposure_pct"))

    cautions: List[str] = []
    if sector_exposure >= 20.0:
        cautions.append(f"{sector} exposure {sector_exposure:.1f}% (high)")
    if mode == "swing" and mmi is not None and _safe_float(mmi) >= 80:
        cautions.append(f"MMI {mmi} (Greed zone — caution)")
    if risk_pct > 2.0:
        cautions.append(f"Risk {risk_pct:.2f}% (above 2% cap)")
    if mode == "intraday" and _safe_float(signal.get("gap_pct")) >= 4.0:
        cautions.append("Large gap >= 4% — watch opening reversal")

    caution_text = "; ".join(cautions) if cautions else "Rules within normal limits; strict SL follow karein."

    if mode == "intraday":
        gap = _safe_float(signal.get("gap_pct"))
        rvol = _safe_float(signal.get("rvol"))
        reason = f"{symbol} Gap {gap:+.2f}% with RVOL {rvol:.2f}x ke saath qualify hua hai."
    else:
        setup = signal.get("setup", "Swing setup")
        reason = f"{symbol} ({sector}) '{setup}' condition match karne par shortlist hua hai."

    return f"Reason: {reason}\nCaution: {caution_text}"


def build_signal_reasoning_card(
    signal: Dict[str, Any],
    mode: str = "swing",
    use_ai: bool = True,
) -> Dict[str, Any]:
    """
    Returns both a structured dict (for PWA JSON) and formatted Telegram text.

    Expected optional keys in `signal`:
      symbol, sector, setup, entry, sl, tp, qty, charges, risk_rs, risk_pct,
      gap_pct, rvol, rank, mmi, sector_exposure_pct
    """
    mode = mode.lower().strip()
    symbol = signal.get("symbol", "UNKNOWN")
    sector = signal.get("sector", "General")
    entry = _safe_float(signal.get("entry"))
    sl = _safe_float(signal.get("sl"))
    tp = _safe_float(signal.get("tp"))
    qty = int(signal.get("qty", 0) or 0)
    charges = _safe_float(signal.get("charges"))
    risk_rs = _safe_float(signal.get("risk_rs"))

    ai_note: Optional[str] = None
    if use_ai:
        prompt = (
            "You are a concise trading risk-journal assistant. Respond in respectful Hinglish "
            "(2 short lines ONLY: 'Reason: ...' and 'Caution: ...'). "
            "Use ONLY the exact numbers provided below. Do NOT invent prices, targets, news, "
            "or buy/sell hype.\n"
            f"Mode: {mode}\n"
            f"Verified signal JSON: {json.dumps(signal, ensure_ascii=False)}"
        )
        ai_note = _call_gemini(prompt, max_tokens=400)

    source = "ai" if ai_note else "fallback"
    summary = ai_note or _deterministic_signal_note(signal, mode)

    header = f"📊 *{symbol}* ({sector}) — {'Intraday' if mode == 'intraday' else 'Swing'} Signal"
    metrics_lines = [
        f"• Entry: ₹{entry:,.2f} | SL: ₹{sl:,.2f} | TP: ₹{tp:,.2f}",
        f"• Qty: {qty} | Risk: ₹{risk_rs:,.2f} | Est. Charges: ₹{charges:,.2f}",
    ]
    if mode == "intraday":
        gap = _safe_float(signal.get("gap_pct"))
        rvol = _safe_float(signal.get("rvol"))
        rank = signal.get("rank", "-")
        metrics_lines.insert(0, f"• Rank: #{rank} | Gap: {gap:+.2f}% | RVOL: {rvol:.2f}x")
    elif signal.get("setup"):
        metrics_lines.insert(0, f"• Setup: {signal['setup']}")

    telegram_text = "\n".join([header, *metrics_lines, "", summary])

    return {
        "symbol": symbol,
        "mode": mode,
        "summary": summary,
        "summary_source": source,
        "telegram_text": telegram_text,
    }


def classify_trade_outcome(trade: Dict[str, Any]) -> str:
    """
    Deterministic tag for every closed/stale trade:
      - WIN
      - STALE_CAPITAL_LOCKUP (e.g., 20D time-stop)
      - EXECUTION_FRICTION (high slippage / double sector exposure)
      - ENVIRONMENT_REGIME (weak Nifty/MMI or sudden gap reversal)
      - NORMAL_VARIANCE_SL
    """
    pnl = _safe_float(trade.get("net_pnl"))
    exit_reason = str(trade.get("exit_reason", "")).upper()

    if pnl > 0:
        return "WIN"
    if "STALE" in exit_reason or int(trade.get("days_held", 0) or 0) >= 20:
        return "STALE_CAPITAL_LOCKUP"
    if _safe_float(trade.get("slippage_pct")) >= 0.10 or bool(trade.get("sector_overlap")):
        return "EXECUTION_FRICTION"
    if (
        bool(trade.get("gap_reversal"))
        or (trade.get("nifty_day_pct") is not None and _safe_float(trade.get("nifty_day_pct")) <= -1.0)
        or (trade.get("mmi_at_entry") is not None and _safe_float(trade.get("mmi_at_entry")) >= 80)
    ):
        return "ENVIRONMENT_REGIME"
    return "NORMAL_VARIANCE_SL"


def build_post_trade_review(
    trades: List[Dict[str, Any]],
    mode: str = "swing",
    use_ai: bool = True,
) -> Dict[str, Any]:
    """
    Weekly 'Kya Galat Hua & Improvement' card with strict anti-overfitting guard.

    Each trade dict can include:
      symbol, sector, net_pnl, exit_reason, days_held, slippage_pct,
      sector_overlap (bool), gap_reversal (bool), nifty_day_pct, mmi_at_entry
    """
    total = len(trades)
    if total == 0:
        msg = "Is hafte koi closed trade nahi tha — review pending."
        return {
            "total_trades": 0,
            "categories": {},
            "sample_ok": False,
            "summary": msg,
            "telegram_text": f"📝 *Weekly Review ({mode.title()})*\n{msg}",
        }

    counts = Counter(classify_trade_outcome(t) for t in trades)
    total_pnl = sum(_safe_float(t.get("net_pnl")) for t in trades)
    wins = counts.get("WIN", 0)
    win_rate = (wins / total) * 100.0
    sample_ok = total >= MIN_SAMPLE_FOR_RULE_TEST

    loss_sectors = Counter(
        t.get("sector", "Unknown") for t in trades if _safe_float(t.get("net_pnl")) < 0
    )
    worst_sector, worst_sector_count = (
        loss_sectors.most_common(1)[0] if loss_sectors else ("None", 0)
    )

    stats = {
        "mode": mode,
        "total_trades": total,
        "wins": wins,
        "win_rate_pct": round(win_rate, 1),
        "net_pnl_rs": round(total_pnl, 2),
        "categories": dict(counts),
        "worst_loss_sector": worst_sector,
        "worst_loss_sector_count": worst_sector_count,
        "sample_ok_for_rule_test": sample_ok,
    }

    fallback_lines = [
        f"• Net PnL: ₹{total_pnl:,.2f} | Win Rate: {win_rate:.1f}% ({wins}/{total})",
        f"• Normal SL: {counts.get('NORMAL_VARIANCE_SL', 0)} | Regime/Gap: {counts.get('ENVIRONMENT_REGIME', 0)}",
        f"• Friction/Overlap: {counts.get('EXECUTION_FRICTION', 0)} | Stale Lockup: {counts.get('STALE_CAPITAL_LOCKUP', 0)}",
    ]
    if worst_sector_count >= 2:
        fallback_lines.append(f"• Loss cluster: {worst_sector} ({worst_sector_count} losses)")

    if not sample_ok:
        fallback_lines.append(
            f"• Guardrail: Sample chhota hai ({total}/{MIN_SAMPLE_FOR_RULE_TEST}) — live rules change mat karein, sirf track karein."
        )
    else:
        fallback_lines.append(
            "• Next test: Sabse bade loss category par alag out-of-sample backtest karke check karein."
        )

    ai_review: Optional[str] = None
    if use_ai:
        prompt = (
            "You are a disciplined quant trade-review coach. Respond in respectful Hinglish "
            "(max 4 short bullet lines covering: kya sahi raha, kya galat hua, aur 1 testable "
            "improvement idea). Use ONLY the exact stats below. "
            "If sample_ok_for_rule_test is false, explicitly warn NOT to change live strategy rules yet.\n"
            f"Verified stats JSON: {json.dumps(stats, ensure_ascii=False)}"
        )
        ai_review = _call_gemini(prompt, max_tokens=400)

    source = "ai" if ai_review else "fallback"
    summary = ai_review or "\n".join(fallback_lines)
    telegram_text = f"📝 *Weekly 'Kya Galat Hua' Review ({mode.title()})*\n{summary}"

    return {
        **stats,
        "summary": summary,
        "summary_source": source,
        "telegram_text": telegram_text,
    }


def enrich_scan_json_with_reasoning(
    scan_data: Dict[str, Any],
    mode: str = "swing",
    use_ai: bool = True,
) -> Dict[str, Any]:
    """
    Adds `reasoning` and `reasoning_source` fields to each item in scan_data['signals']
    without altering any numeric strategy fields. Safe for `docs/latest_scan.json`.
    """
    signals = scan_data.get("signals")
    if not isinstance(signals, list):
        return scan_data

    for sig in signals:
        if isinstance(sig, dict):
            card = build_signal_reasoning_card(sig, mode=mode, use_ai=use_ai)
            sig["reasoning"] = card["summary"]
            sig["reasoning_source"] = card["summary_source"]
    return scan_data


if __name__ == "__main__":
    sample_intraday = {
        "symbol": "ULTRACEMCO",
        "sector": "Cement",
        "rank": 1,
        "gap_pct": 2.35,
        "rvol": 3.4,
        "entry": 11420.0,
        "sl": 11191.6,
        "tp": 11762.6,
        "qty": 8,
        "risk_rs": 1827.2,
        "risk_pct": 1.83,
        "charges": 68.5,
        "sector_exposure_pct": 18.0,
    }
    card = build_signal_reasoning_card(sample_intraday, mode="intraday", use_ai=False)
    print(card["telegram_text"])
    print("-" * 40)

    sample_trades = [
        {"symbol": "INFY", "sector": "IT", "net_pnl": -1250.0, "exit_reason": "SL", "days_held": 3},
        {"symbol": "TCS", "sector": "IT", "net_pnl": -980.0, "exit_reason": "SL", "sector_overlap": True, "days_held": 2},
        {"symbol": "HDFCBANK", "sector": "Banking", "net_pnl": -410.0, "exit_reason": "20D_STALE", "days_held": 21},
        {"symbol": "RELIANCE", "sector": "Energy", "net_pnl": 2840.0, "exit_reason": "TP", "days_held": 6},
    ]
    review = build_post_trade_review(sample_trades, mode="swing", use_ai=False)
    print(review["telegram_text"])
