"""
trade_brain.py — Maddy Trade Brain (Read-Only Observer, Live Guardian & SL Autopsy Doctor).

Safety Guarantee:
  - READ_ONLY = True (NEVER modifies SL, TP, sizing, Risk Gate, or paper trades)
  - 100% deterministic Python forensics (works completely free without any API key)
  - Optional AI Hinglish narrative via ai_analyst.py when GROQ_API_KEY / GEMINI_API_KEY is set
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import math
import pandas as pd

from data_feed import get_sector, safe_float
from journal_sync import compute_indian_delivery_bill

READ_ONLY = True


def _days_between(start_val: Any, end_val: Any = None) -> int:
    try:
        s = pd.to_datetime(str(start_val)[:10], errors="coerce")
        e = pd.Timestamp.now().normalize() if end_val is None else pd.to_datetime(str(end_val)[:10], errors="coerce")
        if pd.isna(s) or pd.isna(e):
            return 0
        return max(0, int((e.normalize() - s.normalize()).days))
    except Exception:
        return 0


def _window_return_pct(df: Optional[pd.DataFrame], start_date: Any, end_date: Any) -> Optional[float]:
    if df is None or df.empty or "Close" not in df.columns:
        return None
    try:
        s = pd.to_datetime(str(start_date)[:10], errors="coerce")
        e = pd.to_datetime(str(end_date)[:10], errors="coerce")
        if pd.isna(s) or pd.isna(e):
            return None
        sub = df.loc[(df.index >= s - pd.Timedelta(days=3)) & (df.index <= e + pd.Timedelta(days=2))]
        if len(sub) < 2:
            return None
        c0 = safe_float(sub["Close"].iloc[0])
        c1 = safe_float(sub["Close"].iloc[-1])
        if c0 <= 0 or c1 <= 0:
            return None
        return round(((c1 - c0) / c0) * 100.0, 2)
    except Exception:
        return None


def analyze_open_positions(
    open_df: pd.DataFrame,
    market_data: Dict[str, pd.DataFrame],
    bench_df: Optional[pd.DataFrame] = None,
    scan_df: Optional[pd.DataFrame] = None,
    regime: str = "NEUTRAL",
) -> List[Dict[str, Any]]:
    """Live progress & health monitor for every OPEN paper position."""
    results: List[Dict[str, Any]] = []
    if open_df is None or open_df.empty:
        return results

    scan_map: Dict[str, Any] = {}
    if scan_df is not None and not scan_df.empty and "Ticker" in scan_df.columns:
        for _, sr in scan_df.iterrows():
            scan_map[str(sr["Ticker"]).upper().strip()] = sr

    for _, row in open_df.iterrows():
        ticker = str(row.get("ticker", "")).upper().strip()
        sector = str(row.get("sector") or get_sector(ticker))
        setup = str(row.get("setup") or "")
        strategy = "Momentum" if "momentum" in setup.lower() else "Balanced"
        entry = safe_float(row.get("entry_price"))
        sl = safe_float(row.get("stop_loss"))
        tp = safe_float(row.get("target"))
        qty = safe_float(row.get("qty"))
        days_held = _days_between(row.get("entry_date"))

        df_t = market_data.get(ticker) if isinstance(market_data, dict) else None
        ltp = safe_float(df_t["Close"].iloc[-1], default=entry) if (df_t is not None and not df_t.empty) else entry
        pnl = (ltp - entry) * qty
        risk_per_share = max(0.01, entry - sl) if entry > sl else max(0.01, entry * 0.05)
        r_mult = round((ltp - entry) / risk_per_share, 2)
        dist_sl_pct = round(((ltp - sl) / ltp) * 100.0, 2) if ltp > 0 else 0.0
        dist_tp_pct = round(((tp - ltp) / ltp) * 100.0, 2) if (ltp > 0 and tp > 0) else 0.0

        sr = scan_map.get(ticker)
        rs_val = safe_float(sr.get("RS_vs_Bench"), default=0.0) if sr is not None else 0.0
        adx_val = safe_float(sr.get("ADX14"), default=0.0) if sr is not None else 0.0
        rsi_val = safe_float(sr.get("RSI14"), default=50.0) if sr is not None else 50.0

        flags: List[str] = []
        risk_points = 0
        if "BEAR" in str(regime).upper():
            flags.append("Macro Bearish (Nifty weak)")
            risk_points += 2
        if rs_val < 0:
            flags.append(f"RS Negative ({rs_val:+.1f}%)")
            risk_points += 2
        if 0 <= dist_sl_pct <= 2.0:
            flags.append(f"Near SL ({dist_sl_pct:.1f}% away)")
            risk_points += 2
        elif dist_sl_pct < 0:
            flags.append("Below SL level (check GTT)")
            risk_points += 3
        if adx_val > 0 and adx_val < 18:
            flags.append(f"Momentum Cooling (ADX {adx_val:.1f})")
            risk_points += 1
        if r_mult >= 1.0:
            flags.append("Break-Even / Trail Zone (+1.0R+)")

        if risk_points >= 3:
            health = "RISKY"
            health_icon = "🔴"
        elif risk_points >= 1:
            health = "WATCH"
            health_icon = "🟡"
        else:
            health = "STRONG"
            health_icon = "🟢"

        results.append({
            "ticker": ticker,
            "sector": sector,
            "strategy": strategy,
            "ltp": round(ltp, 2),
            "entry": round(entry, 2),
            "sl": round(sl, 2),
            "tp": round(tp, 2),
            "pnl": round(pnl, 2),
            "r_mult": r_mult,
            "days_held": days_held,
            "dist_sl_pct": dist_sl_pct,
            "dist_tp_pct": dist_tp_pct,
            "rs": round(rs_val, 2),
            "adx": round(adx_val, 1),
            "rsi": round(rsi_val, 1),
            "health": health,
            "health_icon": health_icon,
            "flags": flags,
        })
    return results


def autopsy_closed_trade(
    row: pd.Series | Dict[str, Any],
    market_data: Dict[str, pd.DataFrame],
    bench_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Forensic post-mortem explaining WHY a closed trade won or hit Stop-Loss."""
    ticker = str(row.get("ticker", "")).upper().strip()
    sector = str(row.get("sector") or get_sector(ticker))
    setup = str(row.get("setup") or "")
    strategy = "Momentum" if "momentum" in setup.lower() else "Balanced"
    entry_date = row.get("entry_date")
    exit_date = row.get("exit_date")
    entry = safe_float(row.get("entry_price"))
    exit_px = safe_float(row.get("exit_price"))
    sl = safe_float(row.get("stop_loss"))
    qty = safe_float(row.get("qty"))

    bill = compute_indian_delivery_bill(entry, exit_px, qty, is_nse=ticker.endswith(".NS"))
    net_pnl = safe_float(bill.get("net_in_hand"))
    gross_pnl = safe_float(bill.get("gross_pnl"))
    charges = safe_float(bill.get("total_charges"))
    days_held = _days_between(entry_date, exit_date)

    stock_ret = _window_return_pct(market_data.get(ticker), entry_date, exit_date)
    nifty_ret = _window_return_pct(bench_df, entry_date, exit_date)

    risk_per_share = max(0.01, entry - sl) if entry > sl else max(0.01, entry * 0.05)
    r_achieved = round((exit_px - entry) / risk_per_share, 2) if entry > 0 else 0.0

    causes: List[str] = []
    if net_pnl > 0:
        primary_cause = "Target / Trail Win"
        lesson = f"Rule-based exit profit me close hua (Net +₹{net_pnl:,.2f}, Charges ₹{charges:,.2f})."
        if charges > 0 and gross_pnl > 0 and charges / max(1.0, gross_pnl) > 0.35:
            causes.append("High Charges Drag (>35% of gross)")
            lesson = "Profit chhota tha, isliye delivery charges ka share zyada raha."
    else:
        if sl > 0 and exit_px < sl * 0.99:
            causes.append("Gap-Down / Slippage")
        if nifty_ret is not None and nifty_ret <= -1.5:
            causes.append(f"Macro Drag (Nifty {nifty_ret:+.1f}%)")
        if stock_ret is not None and nifty_ret is not None and (stock_ret - nifty_ret) <= -2.0:
            causes.append(f"Stock/Sector Weak ({stock_ret - nifty_ret:+.1f}% vs Nifty)")
        if days_held <= 3:
            causes.append(f"Quick Stop-Out ({days_held}d hold)")
        if gross_pnl >= 0 and net_pnl < 0:
            causes.append("Charges Flipped Tiny Win to Loss")
        if not causes:
            causes.append("Normal Market Noise")

        primary_cause = causes[0]
        if primary_cause == "Charges Flipped Tiny Win to Loss":
            lesson = "Trade lagbhag break-even par nikla, STT/DP charges ke baad minor red hua."
        elif "Gap-Down" in primary_cause:
            lesson = "Overnight gap-down se SL ke neeche exit mila — position sizing chhota rakhna hi main shield hai."
        elif "Macro Drag" in primary_cause:
            lesson = "Nifty weak hone ki wajah se stock drag hua — individual setup se zyada market trend ka asar tha."
        elif "Stock/Sector Weak" in primary_cause:
            lesson = "Market se zyada ye stock/sector gira — relative strength exit ke time toot chuki thi."
        else:
            lesson = "Ye 40–50% win-rate swing system ka normal SL loss hai — 1–2 SL dekh kar rules mat badlein."

    return {
        "ticker": ticker,
        "sector": sector,
        "strategy": strategy,
        "entry_date": str(entry_date or ""),
        "exit_date": str(exit_date or ""),
        "days_held": days_held,
        "entry": round(entry, 2),
        "exit": round(exit_px, 2),
        "net_pnl": round(net_pnl, 2),
        "charges": round(charges, 2),
        "r_achieved": r_achieved,
        "primary_cause": primary_cause,
        "causes": causes,
        "nifty_ret": nifty_ret,
        "stock_ret": stock_ret,
        "lesson": lesson,
        "is_win": net_pnl > 0,
    }


def analyze_portfolio_health(
    trades_df: pd.DataFrame,
    market_data: Dict[str, pd.DataFrame],
    bench_df: Optional[pd.DataFrame] = None,
    scan_df: Optional[pd.DataFrame] = None,
    regime: str = "NEUTRAL",
    activity_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Full self-monitoring Brain Report across Open Positions, Closed Trades & Activity Log."""
    if trades_df is None or trades_df.empty:
        return {
            "open_reports": [],
            "closed_autopsies": [],
            "strategy_stats": {},
            "sector_losses": {},
            "cause_counts": {},
            "top_rejections": {},
            "brain_lessons": ["Abhi koi paper trade record nahi hai. Pehla trade close hote hi Brain pattern tracking shuru kar dega."],
        }

    status_s = trades_df["status"].astype(str).str.upper()
    open_df = trades_df[status_s == "OPEN"]
    closed_df = trades_df[status_s == "CLOSED"]

    open_reports = analyze_open_positions(open_df, market_data, bench_df, scan_df, regime=regime)
    closed_autopsies = [autopsy_closed_trade(r, market_data, bench_df) for _, r in closed_df.iterrows()]

    strategy_stats: Dict[str, Dict[str, Any]] = {}
    sector_losses: Dict[str, Dict[str, Any]] = {}
    cause_counts: Dict[str, int] = {}

    for a in closed_autopsies:
        st_name = a["strategy"]
        s = strategy_stats.setdefault(st_name, {"trades": 0, "wins": 0, "net_pnl": 0.0})
        s["trades"] += 1
        s["wins"] += 1 if a["is_win"] else 0
        s["net_pnl"] = round(s["net_pnl"] + a["net_pnl"], 2)

        if not a["is_win"]:
            sec = a["sector"]
            sl_d = sector_losses.setdefault(sec, {"losses": 0, "loss_pnl": 0.0})
            sl_d["losses"] += 1
            sl_d["loss_pnl"] = round(sl_d["loss_pnl"] + a["net_pnl"], 2)
            for c in a["causes"]:
                cause_counts[c] = cause_counts.get(c, 0) + 1

    top_rejections: Dict[str, int] = {}
    if activity_df is not None and not activity_df.empty and "action" in activity_df.columns:
        rej = activity_df[activity_df["action"].astype(str).str.upper().str.contains("SKIP|REJECT|BLOCK", na=False)]
        if not rej.empty and "details" in rej.columns:
            for d_txt in rej["details"].astype(str).head(100):
                key = d_txt.split("(")[0].strip()[:36] or "Other"
                top_rejections[key] = top_rejections.get(key, 0) + 1

    brain_lessons: List[str] = []
    n_closed = len(closed_autopsies)
    if n_closed > 0:
        wins = sum(1 for a in closed_autopsies if a["is_win"])
        total_net = sum(a["net_pnl"] for a in closed_autopsies)
        total_chg = sum(a["charges"] for a in closed_autopsies)
        brain_lessons.append(
            f"Closed Summary: {n_closed} trades | Win Rate {(wins/n_closed)*100:.1f}% | Net ₹{total_net:+,.2f} (Charges ₹{total_chg:,.2f})."
        )
    if cause_counts:
        top_c, top_n = max(cause_counts.items(), key=lambda x: x[1])
        brain_lessons.append(f"Most Common SL Reason: '{top_c}' ({top_n} bar).")
    if sector_losses:
        worst_sec, w_info = min(sector_losses.items(), key=lambda x: x[1]["loss_pnl"])
        brain_lessons.append(
            f"Weakest Sector So Far: {worst_sec} ({w_info['losses']} SL, Net ₹{w_info['loss_pnl']:+,.2f})."
        )
    risky_open = [o["ticker"] for o in open_reports if o["health"] == "RISKY"]
    if risky_open:
        brain_lessons.append(f"Open Risk Watch: {', '.join(risky_open)} par macro/SL pressure hai — manual check karein.")
    if 0 < n_closed < 20:
        brain_lessons.append(
            f"Sample-Size Guard: Abhi sirf {n_closed} closed trades hain — strategy math kam se kam 20–30 trades se pehle mat badlein."
        )

    return {
        "open_reports": open_reports,
        "closed_autopsies": closed_autopsies,
        "strategy_stats": strategy_stats,
        "sector_losses": sector_losses,
        "cause_counts": cause_counts,
        "top_rejections": top_rejections,
        "brain_lessons": brain_lessons,
    }
