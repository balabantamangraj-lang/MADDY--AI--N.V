"""
run_daily_alerts.py — Automated Background GTT Monitor, 5-Guard Auto Paper Buy,
Daily NSE Scanner (with MMI + Earnings Warning), & Sunday Weekly Performance Card.

Runs via GitHub Actions (100% Free) or exact-time webhook trigger (cron-job.org):
- MADDY_RUN_MODE=gtt_only      : Market-hours Auto-GTT SL/TP + Trailing SL monitor (silent unless triggered).
- MADDY_RUN_MODE=daily_full    : GTT check + full NSE READY scan + MMI + Earnings Warning + 5-Guard Auto Paper Buy.
- MADDY_RUN_MODE=weekly_report     : Sunday 10:00 AM IST Weekly Portfolio Performance Telegram Card.
- MADDY_RUN_MODE=monthly_rebalance : 1st-of-month 09:15 AM IST Top-5 Momentum Rotation Auto Paper Sell + Buy & Alert.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, List

import pandas as pd

from alerts import format_signal_message, send_telegram_alert
from backtest import get_current_top5_allocation
from data_feed import BENCHMARK_TICKER, DEFAULT_WATCHLIST, fetch_ohlcv, get_sector, load_watchlist_data, safe_float
from journal_sync import (
    IST,
    append_signals_to_github,
    check_and_apply_gtt_exits,
    compute_indian_delivery_bill,
    is_cloud_sync_configured,
    log_activity,
    pull_journal_from_github,
    push_journal_to_github,
)
from market_intel import compute_market_mood
from news_shield import fetch_market_news_feed, get_news_shield
from news_brain import analyze_news_and_build_radar, format_news_brain_telegram_snippet
from ai_analyst import is_ai_configured
from risk import RiskConfig, calculate_position_size, compute_portfolio_heat, evaluate_trade_gate
from scanner import check_nifty_regime, scan_watchlist


# Official NSE India Market Holidays (auto-skip bot scans on exchange holidays)
NSE_HOLIDAYS = {
    "2026-12-25",  # Christmas
    "2027-01-26",  # Republic Day
    "2027-03-22",  # Holi
    "2027-03-26",  # Good Friday
    "2027-04-14",  # Dr. Baba Saheb Ambedkar Jayanti
    "2027-05-01",  # Maharashtra Day
    "2027-08-15",  # Independence Day
    "2027-10-02",  # Mahatma Gandhi Jayanti
    "2027-12-25",  # Christmas
}


def run_background_gtt_check(ist_now: str, preloaded_data: dict | None = None) -> None:
    """Pull cloud paper journal, check SL/Target + Trailing SL GTT triggers, auto-close, sync, and alert on Telegram."""
    if not is_cloud_sync_configured():
        print("GTT check skipped: GITHUB_TOKEN or GITHUB_REPO not set.")
        return

    journal_df, msg = pull_journal_from_github()
    if journal_df is None or journal_df.empty:
        print("GTT check: no cloud journal found.", msg)
        return

    open_df = journal_df[journal_df["status"].astype(str).str.upper() == "OPEN"]
    if open_df.empty:
        print("GTT check: zero OPEN paper positions.")
        return

    price_data = dict(preloaded_data) if preloaded_data else {}
    for ticker in open_df["ticker"].dropna().unique():
        t_str = str(ticker).strip()
        if t_str and t_str not in price_data:
            df_t = fetch_ohlcv(t_str, period="3mo")
            if not df_t.empty:
                price_data[t_str] = df_t

    orig_sls = open_df.set_index("ticker")["stop_loss"].to_dict()
    updated_df, closed_events = check_and_apply_gtt_exits(journal_df, price_data, enable_trailing=True)

    # Check if any open position had its trailing SL ratcheted upward
    new_open = updated_df[updated_df["status"].astype(str).str.upper() == "OPEN"]
    sl_trailed = []
    for _, r in new_open.iterrows():
        t = str(r["ticker"])
        old_sl = safe_float(orig_sls.get(t, 0.0))
        new_sl = safe_float(r["stop_loss"])
        if old_sl > 0 and new_sl > old_sl + 0.01:
            sl_trailed.append((t, old_sl, new_sl))

    if not closed_events and not sl_trailed:
        print(f"GTT check ({ist_now}): {len(open_df)} open position(s) checked — no SL/Target hit.")
        log_activity("GTT_CHECK", "ALL", f"Checked {len(open_df)} open trade(s) — no SL/Target hit", source="BOT")
        return

    commit_parts = []
    if closed_events:
        commit_parts.append(f"Auto-GTT close ({len(closed_events)})")
    if sl_trailed:
        commit_parts.append(f"Trailing SL update ({len(sl_trailed)})")
    ok_push, push_msg = push_journal_to_github(
        updated_df,
        commit_msg=f"{' + '.join(commit_parts)} at {ist_now}",
    )
    print("GTT Cloud Sync:", ok_push, push_msg)

    for t, old_sl, new_sl in sl_trailed:
        curr = "₹" if t.endswith(".NS") else "$"
        send_telegram_alert(
            f"🛡️ MADDY AI — TRAILING SL RAISED ({ist_now})\n"
            f"Stock: {t}\n"
            f"Stop-Loss: {curr}{old_sl:,.2f} -> {curr}{new_sl:,.2f} (Profit Locked!)"
        )
        log_activity("TRAILING_SL_UP", t, f"SL raised {curr}{old_sl:,.2f} -> {curr}{new_sl:,.2f}", source="BOT_GTT")

    for ev in closed_events:
        curr = "₹" if ev["ticker"].endswith(".NS") else "$"
        icon = "🎯" if "TARGET" in ev["reason"] else ("🛡️" if "TRAIL" in ev["reason"] else "🛑")
        pnl_sign = "+" if ev["realized_pnl"] >= 0 else ""
        net_pct = ev.get("net_pnl_pct", 0.0)
        res_lbl = ev.get("result", "CLOSED")
        alert_msg = (
            f"{icon} MADDY AI — {ev['reason']} [{res_lbl}] ({ist_now})\n"
            f"Stock: {ev['ticker']} ({ev['sector']})\n"
            f"Entry: {curr}{ev['entry_price']:,.2f} -> Exit: {curr}{ev['exit_price']:,.2f}\n"
            f"Qty: {ev['qty']} | Net P&L (after exact taxes & DP): {curr}{pnl_sign}{ev['realized_pnl']:,.2f} ({net_pct:+.2f}%)\n"
            f"Exit Date: {ev.get('exit_date', ist_now)} | Saved to GitHub Cloud."
        )
        ok_tg, info_tg = send_telegram_alert(alert_msg)
        print(f"Sent GTT Telegram alert for {ev['ticker']}:", ok_tg, info_tg)
        log_activity(
            ev["reason"].replace(" ", "_"),
            str(ev["ticker"]),
            f"Auto-closed @ {curr}{ev['exit_price']:,.2f} | Net P&L: {curr}{ev['realized_pnl']:+,.2f} ({net_pct:+.2f}%)",
            source="BOT_GTT",
        )


def run_weekly_performance_report(ist_now: str, capital: float) -> None:
    """Send Sunday Weekly Portfolio Performance Card to Telegram."""
    if not is_cloud_sync_configured():
        print("Weekly report skipped: GitHub cloud sync not configured.")
        return

    journal_df, _ = pull_journal_from_github()
    if journal_df is None or journal_df.empty:
        send_telegram_alert(f"📊 MADDY AI — WEEKLY REPORT ({ist_now})\nNo paper trades logged yet.")
        return

    open_df = journal_df[journal_df["status"].astype(str).str.upper() == "OPEN"]
    closed_df = journal_df[journal_df["status"].astype(str).str.upper() == "CLOSED"]

    realized = safe_float(closed_df["realized_pnl"].sum()) if not closed_df.empty else 0.0
    wins = int((closed_df["realized_pnl"] > 0).sum()) if not closed_df.empty else 0
    total_closed = len(closed_df)
    win_rate = (wins / total_closed * 100.0) if total_closed > 0 else 0.0

    unrealized = 0.0
    open_pos_dict: Dict[str, dict] = {}
    pos_lines: List[str] = []
    for _, r in open_df.iterrows():
        t = str(r["ticker"]).strip()
        ep = safe_float(r["entry_price"])
        sl = safe_float(r["stop_loss"])
        qty = float(r["qty"])
        df_t = fetch_ohlcv(t, period="1mo")
        ltp = safe_float(df_t["Close"].iloc[-1]) if not df_t.empty else ep
        pnl = (ltp - ep) * qty
        pct = ((ltp - ep) / ep * 100.0) if ep > 0 else 0.0
        unrealized += pnl
        open_pos_dict[t] = {"entry": ep, "stop_loss": sl, "qty": qty, "sector": str(r.get("sector", "")) or get_sector(t)}
        icon = "🟢" if pnl >= 0 else "🔴"
        pos_lines.append(f"{icon} {t}: ₹{pnl:+,.0f} ({pct:+.1f}%) | SL ₹{sl:,.0f}")

    total_equity = capital + realized + unrealized
    net_ret_pct = ((total_equity - capital) / capital * 100.0) if capital > 0 else 0.0
    heat_pct = compute_portfolio_heat(open_pos_dict, max(1.0, total_equity)) * 100.0

    body = (
        f"📊 MADDY AI — SUNDAY WEEKLY REPORT ({ist_now})\n"
        f"Total Equity: ₹{total_equity:,.2f} ({net_ret_pct:+.2f}%)\n"
        f"Closed P&L ({total_closed} trades, {win_rate:.0f}% Win): ₹{realized:+,.2f}\n"
        f"Open P&L ({len(open_df)} open): ₹{unrealized:+,.2f}\n"
        f"Portfolio Heat: {heat_pct:.2f}% / 5.00%\n"
    )
    if pos_lines:
        body += "\nOpen Positions:\n" + "\n".join(pos_lines)
    send_telegram_alert(body)
    log_activity("WEEKLY_REPORT", "PORTFOLIO", f"Equity ₹{total_equity:,.0f} ({net_ret_pct:+.2f}%) | Heat {heat_pct:.2f}%", source="BOT")


def _try_auto_paper_buys(
    ready_df: pd.DataFrame,
    stock_data: Dict[str, pd.DataFrame],
    capital: float,
    mmi_score: float,
    earnings_map: Dict[str, bool],
    ist_now: str,
) -> List[dict]:
    """
    5-Guard Auto Paper Buy Engine:
      Guard 1: Nifty Regime BULLISH (already verified before calling)
      Guard 2: MMI < 80 (Not Extreme Greed)
      Guard 3: No Earnings Warning within 10 days
      Guard 4: Institutional Risk Gate (5% Heat, 30% Sector, 0.80 Correlation, Duplicate, Kill-Switch)
      Guard 5: Sufficient Free Cash for position cost
    """
    if not is_cloud_sync_configured() or ready_df.empty:
        return []
    if mmi_score >= 80.0:
        print(f"Auto Paper Buy paused: MMI {mmi_score:.1f} >= 80 (Extreme Greed guard).")
        log_activity("AUTO_BUY_SKIP", "MMI", f"Blocked by MMI {mmi_score:.1f} >= 80", source="BOT")
        return []

    journal_df, _ = pull_journal_from_github()
    if journal_df is None:
        journal_df = pd.DataFrame(
            columns=[
                "id", "ticker", "sector", "setup", "entry_date", "entry_price",
                "stop_loss", "target", "qty", "status", "exit_date", "exit_price",
                "realized_pnl", "net_pnl_pct", "result",
            ]
        )

    open_df = journal_df[journal_df["status"].astype(str).str.upper() == "OPEN"] if not journal_df.empty else pd.DataFrame()
    closed_df = journal_df[journal_df["status"].astype(str).str.upper() == "CLOSED"] if not journal_df.empty else pd.DataFrame()
    latest_prices = {t: safe_float(df["Close"].iloc[-1]) for t, df in stock_data.items() if not df.empty}
    close_mat = {t: df["Close"] for t, df in stock_data.items() if not df.empty and "Close" in df.columns}
    returns_df = pd.DataFrame(close_mat).pct_change() if close_mat else pd.DataFrame()

    open_pos: Dict[str, dict] = {}
    invested_cost = 0.0
    unrealized = 0.0
    for _, pr in open_df.iterrows():
        pt = str(pr["ticker"]).strip()
        pe = safe_float(pr["entry_price"])
        pq = float(pr["qty"])
        ltp = latest_prices.get(pt, pe)
        invested_cost += pe * pq
        unrealized += (ltp - pe) * pq
        open_pos[pt] = {
            "entry": pe,
            "stop_loss": safe_float(pr["stop_loss"]),
            "qty": pq,
            "sector": str(pr.get("sector", "")) or get_sector(pt),
        }

    realized = safe_float(closed_df["realized_pnl"].sum()) if not closed_df.empty else 0.0
    live_equity = max(1.0, capital + realized + unrealized)
    live_peak = max(capital, live_equity)
    free_cash = capital + realized - invested_cost

    risk_cfg = RiskConfig()
    next_id = int(pd.to_numeric(journal_df["id"], errors="coerce").max()) + 1 if (not journal_df.empty and "id" in journal_df.columns and pd.to_numeric(journal_df["id"], errors="coerce").notna().any()) else 1
    ist_ts_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M")

    bought: List[dict] = []
    new_rows = []
    for _, row in ready_df.iterrows():
        ticker = str(row["Ticker"]).strip()
        if earnings_map.get(ticker, False):
            print(f"Auto Paper Buy skipped {ticker}: Earnings Warning active.")
            continue

        entry_p = round(float(row["Entry"]), 2)
        sl_p = round(float(row["StopLoss"]), 2)
        tp_p = round(float(row["Target"]), 2)

        approved, qty, reason = evaluate_trade_gate(
            ticker=ticker,
            entry_price=entry_p,
            stop_loss=sl_p,
            equity=live_equity,
            peak_equity=live_peak,
            open_positions=open_pos,
            returns_df=returns_df,
            current_prices=latest_prices,
            config=risk_cfg,
            allow_fractional=False,
        )
        if not approved or qty <= 0:
            print(f"Auto Paper Buy blocked {ticker}: {reason}")
            continue

        cost = entry_p * qty
        if cost > free_cash:
            qty = int(free_cash // entry_p)
            cost = entry_p * qty
        if qty <= 0:
            print(f"Auto Paper Buy skipped {ticker}: Insufficient free cash (₹{free_cash:,.0f}).")
            continue

        free_cash -= cost
        open_pos[ticker] = {"entry": entry_p, "stop_loss": sl_p, "qty": float(qty), "sector": str(row["Sector"])}
        new_row = {
            "id": next_id,
            "ticker": ticker,
            "sector": str(row["Sector"]),
            "setup": (str(row["Setup"]) if str(row["Setup"]).startswith(("Balanced", "Momentum")) else f"Balanced · {row['Setup']}"),
            "entry_date": ist_ts_str,
            "entry_price": entry_p,
            "stop_loss": sl_p,
            "target": tp_p,
            "qty": float(qty),
            "status": "OPEN",
            "exit_date": "",
            "exit_price": "",
            "realized_pnl": 0.0,
            "net_pnl_pct": 0.0,
            "result": "OPEN",
        }
        next_id += 1
        new_rows.append(new_row)
        bought.append(new_row)

    if new_rows:
        updated_df = pd.concat([pd.DataFrame(new_rows), journal_df], ignore_index=True)
        ok_push, push_msg = push_journal_to_github(
            updated_df,
            commit_msg=f"5-Guard Auto Paper Buy ({len(new_rows)} trade(s)) at {ist_now}",
        )
        print("Auto Paper Buy Cloud Sync:", ok_push, push_msg)
        for b in bought:
            send_telegram_alert(
                f"🤖 MADDY AI — 5-GUARD AUTO PAPER BUY ({ist_now})\n"
                f"Stock: {b['ticker']} ({b['sector']})\n"
                f"Qty: {int(b['qty'])} @ ₹{b['entry_price']:,.2f} | SL: ₹{b['stop_loss']:,.2f} | TP: ₹{b['target']:,.2f}\n"
                f"Guards: Regime BULLISH · MMI {mmi_score:.0f} < 80 · No Earnings · Risk Gate PASS"
            )
            log_activity(
                "AUTO_PAPER_BUY",
                b["ticker"],
                f"Qty {int(b['qty'])} @ ₹{b['entry_price']:,.2f} | SL ₹{b['stop_loss']:,.2f} | TP ₹{b['target']:,.2f}",
                source="BOT_AUTO_BUY",
            )
    return bought




def _execute_auto_rebalance_paper(
    plan: dict,
    stock_data: dict,
    ist_now: str,
    capital: float,
) -> dict:
    """
    Idempotent Auto Paper SELL + BUY for Top-5 Momentum Rotation only.
    - Strictly isolated to setup starting with 'Momentum' (never touches Balanced/manual trades).
    - Paper journal only (broker_feed stays READ_ONLY = True).
    - Single atomic push_journal_to_github() at the end.
    """
    summary = {"sold": [], "bought": [], "kept": [], "skipped": "", "synced": False}
    if not is_cloud_sync_configured():
        summary["skipped"] = "Cloud sync not configured (GITHUB_TOKEN / GITHUB_REPO missing)."
        return summary

    journal_df, j_status = pull_journal_from_github()
    if journal_df is None:
        if "not found" in str(j_status).lower() or "404" in str(j_status):
            journal_df = pd.DataFrame()
        else:
            summary["skipped"] = f"Could not pull cloud journal ({j_status})."
            return summary

    journal_df = journal_df.copy()
    tbl = plan.get("table", pd.DataFrame())
    shield_active = bool(plan.get("shield_active", False))
    desired_map = {}
    if not shield_active and tbl is not None and not tbl.empty:
        for _, r in tbl.iterrows():
            desired_map[str(r["Ticker"]).strip()] = r

    ist_ts_str = datetime.now(IST).strftime("%Y-%m-%d %H:%M")

    # Helper to get latest NSE close price
    def _latest_price(sym: str, fallback: float = 0.0) -> float:
        df_s = stock_data.get(sym)
        if df_s is not None and not df_s.empty and "Close" in df_s.columns:
            try:
                px = float(df_s["Close"].iloc[-1])
                if px > 0:
                    return round(px, 2)
            except Exception:
                pass
        return round(float(fallback), 2)

    # Step A: Auto Paper SELL dropped Momentum positions (or ALL Momentum on Bear Shield)
    open_mom_tickers = set()
    if not journal_df.empty and "status" in journal_df.columns and "setup" in journal_df.columns:
        for idx, row in journal_df.iterrows():
            st = str(row.get("status", "")).upper().strip()
            setup_str = str(row.get("setup", "")).strip()
            if st != "OPEN" or not setup_str.startswith("Momentum"):
                continue

            ticker = str(row.get("ticker", "")).strip()
            if not shield_active and ticker in desired_map:
                open_mom_tickers.add(ticker)
                summary["kept"].append(ticker)
                continue

            entry_p = safe_float(row.get("entry_price"), 0.0)
            qty = safe_float(row.get("qty"), 0.0)
            exit_p = _latest_price(ticker, fallback=entry_p)
            if entry_p <= 0 or qty <= 0 or exit_p <= 0:
                continue

            bill = compute_indian_delivery_bill(entry_p, exit_p, qty, is_nse=True)
            reason = "BEAR_SHIELD_EXIT" if shield_active else "REBALANCE_SELL"
            journal_df.at[idx, "status"] = "CLOSED"
            journal_df.at[idx, "exit_date"] = ist_ts_str
            journal_df.at[idx, "exit_price"] = exit_p
            journal_df.at[idx, "realized_pnl"] = bill["net_in_hand"]
            journal_df.at[idx, "net_pnl_pct"] = bill["net_pct"]
            journal_df.at[idx, "result"] = reason
            summary["sold"].append({
                "ticker": ticker,
                "qty": int(qty),
                "entry_price": entry_p,
                "exit_price": exit_p,
                "net_pnl": bill["net_in_hand"],
                "net_pct": bill["net_pct"],
                "charges": bill["total_charges"],
                "reason": reason,
            })

    # Recompute equity & free cash after Step A sells
    realized = 0.0
    invested_cost = 0.0
    invested_val = 0.0
    if not journal_df.empty and "status" in journal_df.columns:
        closed_mask = journal_df["status"].astype(str).str.upper() == "CLOSED"
        if "realized_pnl" in journal_df.columns:
            realized = float(pd.to_numeric(journal_df.loc[closed_mask, "realized_pnl"], errors="coerce").fillna(0.0).sum())
        open_mask = journal_df["status"].astype(str).str.upper() == "OPEN"
        for _, r in journal_df.loc[open_mask].iterrows():
            tk = str(r.get("ticker", "")).strip()
            ep = safe_float(r.get("entry_price"), 0.0)
            q = safe_float(r.get("qty"), 0.0)
            lp = _latest_price(tk, fallback=ep)
            invested_cost += ep * q
            invested_val += lp * q

    free_cash = max(0.0, capital + realized - invested_cost)
    live_equity = capital + realized - invested_cost + invested_val

    # Step B: Auto Paper BUY new Top-5 Momentum leaders (skipped if Bear Shield active)
    new_rows = []
    if not shield_active and desired_map:
        next_id = (
            int(pd.to_numeric(journal_df["id"], errors="coerce").max()) + 1
            if (not journal_df.empty and "id" in journal_df.columns and pd.to_numeric(journal_df["id"], errors="coerce").notna().any())
            else 1
        )
        slot_budget = live_equity / max(len(desired_map), 5)
        for ticker, r in desired_map.items():
            if ticker in open_mom_tickers:
                continue
            # Also avoid duplicating if already OPEN under any setup
            if (
                not journal_df.empty
                and "status" in journal_df.columns
                and "ticker" in journal_df.columns
                and ((journal_df["status"].astype(str).str.upper() == "OPEN") & (journal_df["ticker"].astype(str).str.strip() == ticker)).any()
            ):
                summary["kept"].append(f"{ticker} (already open)")
                continue

            entry_p = round(safe_float(r["Price"], 0.0), 2)
            if entry_p <= 0:
                continue
            alloc = min(free_cash, slot_budget)
            qty = int(alloc // entry_p)
            if qty <= 0:
                continue

            crash_sl = round(safe_float(r.get("CrashStop(-10%)"), entry_p * 0.90), 2)
            # Keep target > 0 so journal_sync.py daily GTT keeps monitoring CrashStop(-10%)
            target_px = round(entry_p * 2.50, 2)
            free_cash -= entry_p * qty
            new_row = {
                "id": next_id,
                "ticker": ticker,
                "sector": str(r.get("Sector", get_sector(ticker))),
                "setup": "Momentum · Top-5 Rotation",
                "entry_date": ist_ts_str,
                "entry_price": entry_p,
                "stop_loss": crash_sl,
                "target": target_px,
                "qty": float(qty),
                "status": "OPEN",
                "exit_date": "",
                "exit_price": "",
                "realized_pnl": 0.0,
                "net_pnl_pct": 0.0,
                "result": "OPEN",
            }
            next_id += 1
            new_rows.append(new_row)
            summary["bought"].append(new_row)

    # Step C: Single atomic cloud save if anything changed
    if summary["sold"] or new_rows:
        updated_df = pd.concat([pd.DataFrame(new_rows), journal_df], ignore_index=True) if new_rows else journal_df
        ok_push, push_msg = push_journal_to_github(
            updated_df,
            commit_msg=f"Auto Rebalance Paper ({len(summary['sold'])} sell, {len(new_rows)} buy) at {ist_now}",
        )
        summary["synced"] = ok_push
        print("Auto Rebalance Cloud Sync:", ok_push, push_msg)
        for s in summary["sold"]:
            log_activity(
                "AUTO_PAPER_SELL",
                s["ticker"],
                f"{s['reason']} | Qty {s['qty']} @ ₹{s['exit_price']:,.2f} | Net ₹{s['net_pnl']:+,.2f} ({s['net_pct']:+.2f}%)",
                source="BOT_REBALANCE",
            )
        for b in summary["bought"]:
            log_activity(
                "AUTO_PAPER_BUY",
                b["ticker"],
                f"Momentum Top-5 | Qty {int(b['qty'])} @ ₹{b['entry_price']:,.2f} | CrashStop ₹{b['stop_loss']:,.2f}",
                source="BOT_REBALANCE",
            )
    else:
        summary["synced"] = True

    return summary


def run_monthly_rebalance_alert(ist_now: str, capital: float, auto_rebalance_paper: bool = True) -> None:
    """1st-of-month Top-5 Momentum Rotation Auto Paper SELL + BUY + Telegram Card."""
    nifty_df = fetch_ohlcv(BENCHMARK_TICKER, period="15mo")
    stock_data = load_watchlist_data(DEFAULT_WATCHLIST, period="15mo")
    if nifty_df.empty or not stock_data:
        send_telegram_alert(f"MADDY AI — MONTHLY REBALANCE ({ist_now})\nCould not fetch NSE data today.")
        return

    plan = get_current_top5_allocation(
        stock_data=stock_data,
        nifty_df=nifty_df,
        capital=capital,
        allow_fractional=False,
        top_n=5,
        emergency_stop_pct=0.10,
    )
    tbl = plan.get("table", pd.DataFrame())
    mode_lbl = str(plan.get("mode", "NO DATA"))

    exec_summary = None
    if auto_rebalance_paper:
        exec_summary = _execute_auto_rebalance_paper(plan, stock_data, ist_now, capital)

    lines = [
        f"🟣 MADDY AI — TOP-5 MOMENTUM REBALANCE ({ist_now})",
        f"Status: {mode_lbl}",
        f"Reference Capital: ₹{capital:,.0f} (Equal Weight)",
    ]
    if plan.get("shield_active"):
        lines.append("⚠️ Bear Shield active — hold cash / gold shield until Nifty > EMA50.")
    if tbl is not None and not tbl.empty:
        lines.append("")
        for _, r in tbl.iterrows():
            lines.append(
                f"{int(r['Rank'])}. {r['Ticker']} ({r['Sector']}) — ₹{float(r['Price']):,.2f} | "
                f"Weight {r['Weight%']} (₹{float(r['Alloc']):,.0f}, Qty {int(r['Qty'])}) | "
                f"CrashStop ₹{float(r['CrashStop(-10%)']):,.2f} | Score {r['MomScore']}"
            )
    else:
        lines.append("No qualifying momentum leaders above EMA50 right now.")

    if exec_summary is not None:
        lines.append("")
        lines.append("🤖 AUTO PAPER EXECUTION (Broker stays READ-ONLY):")
        if exec_summary.get("skipped"):
            lines.append(f"• Skipped: {exec_summary['skipped']}")
        else:
            if exec_summary["sold"]:
                lines.append(f"• SOLD ({len(exec_summary['sold'])}):")
                for s in exec_summary["sold"]:
                    lines.append(
                        f"  - {s['ticker']} Qty {s['qty']} @ ₹{s['exit_price']:,.2f} | "
                        f"Net ₹{s['net_pnl']:+,.2f} ({s['net_pct']:+.2f}%) | Chg ₹{s['charges']:,.2f} [{s['reason']}]"
                    )
            if exec_summary["bought"]:
                lines.append(f"• BOUGHT ({len(exec_summary['bought'])}):")
                for b in exec_summary["bought"]:
                    lines.append(
                        f"  - {b['ticker']} Qty {int(b['qty'])} @ ₹{b['entry_price']:,.2f} | CrashStop ₹{b['stop_loss']:,.2f}"
                    )
            if exec_summary["kept"]:
                lines.append(f"• KEPT: {', '.join(exec_summary['kept'])}")
            if not exec_summary["sold"] and not exec_summary["bought"]:
                lines.append("• No changes needed today (portfolio already aligned).")
            if not exec_summary["synced"]:
                lines.append("• ⚠️ Warning: GitHub Cloud sync failed.")

    lines.append("")
    lines.append("Note: Daily Balanced (Fixed TP) scan continues separately at 3:10 PM IST.")
    msg = "\n".join(lines)
    ok, info = send_telegram_alert(msg)
    print("Sent monthly rebalance alert:", ok, info)
    log_activity(
        "MONTHLY_REBALANCE",
        "TOP5_MOM",
        f"{mode_lbl} | {len(tbl) if tbl is not None else 0} pick(s) | auto_paper={auto_rebalance_paper}",
        source="BOT",
    )


def main() -> None:
    run_mode = os.environ.get("MADDY_RUN_MODE", "daily_full").strip().lower()
    capital = float(os.environ.get("MADDY_CAPITAL", "100000"))
    sl_mult = float(os.environ.get("MADDY_SL_MULT", "2.0"))
    tp_mult = float(os.environ.get("MADDY_TP_MULT", "3.5"))
    auto_paper_buy = os.environ.get("MADDY_AUTO_PAPER_BUY", "true").strip().lower() in ("1", "true", "yes", "on")
    auto_rebalance_paper = os.environ.get("MADDY_AUTO_REBALANCE_PAPER", "true").strip().lower() in ("1", "true", "yes", "on")

    ist_dt = datetime.now(IST)
    ist_now = ist_dt.strftime("%d %b %Y, %I:%M %p IST")

    # Mode 0a: Sunday Weekly Performance Report
    if run_mode == "weekly_report":
        run_weekly_performance_report(ist_now, capital)
        return

    # Mode 0b: 1st-of-month Top-5 Momentum Rotation Rebalance Alert
    if run_mode == "monthly_rebalance":
        run_monthly_rebalance_alert(ist_now, capital, auto_rebalance_paper=auto_rebalance_paper)
        return

    if ist_dt.strftime("%Y-%m-%d") in NSE_HOLIDAYS and os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch":
        print(f"NSE Holiday ({ist_dt.strftime('%Y-%m-%d')}) — auto-skipping scheduled scan.")
        log_activity("NSE_HOLIDAY_SKIP", "NSE", f"Skipped scheduled run on NSE holiday ({ist_now})", source="BOT")
        return

    # Mode 1: Fast silent background GTT monitor (only alerts if SL/Target hits or SL trails)
    if run_mode == "gtt_only":
        run_background_gtt_check(ist_now)
        return

    # Mode 2: Full Daily NSE Scan + GTT monitor + 5-Guard Auto Paper Buy (3:10 PM IST)
    nifty_df = fetch_ohlcv(BENCHMARK_TICKER, period="1y")
    stock_data = load_watchlist_data(DEFAULT_WATCHLIST, period="1y")

    run_background_gtt_check(ist_now, preloaded_data=stock_data)

    if nifty_df.empty or not stock_data:
        send_telegram_alert(f"MADDY AI ({ist_now})\nCould not fetch NSE data today. Please check dashboard.")
        return

    regime = check_nifty_regime(nifty_df)
    mood = compute_market_mood(stock_data, nifty_df, is_nse=True)
    mmi_score = safe_float(mood.get("score", 50.0), default=50.0)
    mmi_zone = str(mood.get("zone", "Neutral"))

    scan_df = scan_watchlist(
        stock_data=stock_data,
        sl_mult=sl_mult,
        tp_mult=tp_mult,
        regime_bullish=regime["is_bullish"],
        nifty_roc20=regime.get("roc20", 0.0),
    )

    header = (
        f"MADDY AI — DAILY NSE SCAN ({ist_now})\n"
        f"Nifty 50: {regime['label']} (Close: {regime['close']:,.2f})\n"
        f"Market Mood (MMI): {mmi_score:.0f}/100 ({mmi_zone})"
    )

    if not regime["is_bullish"]:
        ok, info = send_telegram_alert(f"{header}\nMacro Bearish — Cash Safe mode active. No new trades today.")
        print("Sent bearish summary:", ok, info)
        return

    ready_df = scan_df[scan_df["Status"] == "READY"] if not scan_df.empty else scan_df
    if ready_df.empty:
        top_watch = scan_df.head(3)[["Ticker", "Score", "Setup"]].to_dict("records") if not scan_df.empty else []
        watch_lines = "\n".join(f"- {r['Ticker']}: {r['Score']}/100 ({r['Setup']})" for r in top_watch)
        msg = f"{header}\nNo READY signals (Score >= 75) today.\nTop Watchlist:\n{watch_lines}"
        ok, info = send_telegram_alert(msg)
        print("Sent no-signal summary:", ok, info)
        log_activity("DAILY_SCAN", "NIFTY50", f"Regime {regime['label']} | MMI {mmi_score:.0f} | 0 READY", source="BOT")
        return

    risk_cfg = RiskConfig()
    today_str = ist_dt.strftime("%Y-%m-%d")
    sig_rows = []
    earnings_map: Dict[str, bool] = {}

    send_telegram_alert(f"{header}\n{len(ready_df)} READY Signal(s) detected:")
    for _, row in ready_df.iterrows():
        ticker = str(row["Ticker"])
        qty = calculate_position_size(capital, float(row["Entry"]), float(row["StopLoss"]), risk_cfg)
        alert_text = format_signal_message(row.to_dict(), qty)
        try:
            ns = get_news_shield(ticker)
            has_earn = bool(ns.get("earnings_warning", False))
            earnings_map[ticker] = has_earn
            if has_earn:
                alert_text += f"\n⚠️ EARNINGS WARNING: Results on {ns.get('next_earnings_date', 'soon')} — avoid fresh entry!"
        except Exception:
            earnings_map[ticker] = False

        ok, info = send_telegram_alert(alert_text)
        print(f"Sent alert for {ticker}:", ok, info)
        sig_rows.append(
            {
                "Date": today_str,
                "Ticker": ticker,
                "Sector": row["Sector"],
                "Setup": row["Setup"],
                "Score": row["Score"],
                "Signal_Price": round(float(row["Entry"]), 2),
                "SL": round(float(row["StopLoss"]), 2),
                "Target": round(float(row["Target"]), 2),
                "Status": "OPEN",
            }
        )

    if auto_paper_buy:
        _try_auto_paper_buys(
            ready_df=ready_df,
            stock_data=stock_data,
            capital=capital,
            mmi_score=mmi_score,
            earnings_map=earnings_map,
            ist_now=ist_now,
        )

    if sig_rows:
        log_activity(
            "DAILY_SCAN",
            ",".join(r["Ticker"] for r in sig_rows[:5]),
            f"Regime {regime['label']} | MMI {mmi_score:.0f} | {len(sig_rows)} READY signal(s)",
            source="BOT",
        )
    if is_ai_configured():
        try:
            _news_feed = fetch_market_news_feed("India (NSE)")
            _nb_out = analyze_news_and_build_radar(
                news_items=_news_feed,
                open_tickers=[],
                scan_df=scan_df,
                market_mode="India (NSE)",
                mmi_score=mmi_score,
                regime_label=str(regime.get("label", "NEUTRAL")),
            )
            _nb_msg = format_news_brain_telegram_snippet(_nb_out)
            if _nb_msg:
                send_telegram_alert(_nb_msg)
                log_activity("NEWS_BRAIN", "NIFTY50", f"Mood {_nb_out.get('overall_mood', 'MIXED')}", source="BOT_AI")
        except Exception as _nb_err:
            print("News Brain optional step skipped:", _nb_err)

    if sig_rows and is_cloud_sync_configured():
        ok_sig, msg_sig = append_signals_to_github(pd.DataFrame(sig_rows))
        print("Daily Signals Log:", ok_sig, msg_sig)


if __name__ == "__main__":
    main()
