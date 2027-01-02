"""
app.py — Maddy AI Complete 5-Tab Personal Quant Terminal (Mobile + Desktop).
Deploy free from your phone via GitHub + Streamlit Community Cloud!
"""

from __future__ import annotations

import base64
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from ai_analyst import ask_maddy_ai, build_live_context, is_ai_configured
from voice_ai import synthesize_voice_reply
from alerts import format_signal_message, send_telegram_alert
from journal_sync import IST, compute_indian_delivery_bill, check_and_apply_gtt_exits, fetch_activity_log, is_cloud_sync_configured, log_activity, pull_journal_from_github, push_journal_to_github
from market_intel import compute_market_mood, get_company_health
from news_shield import fetch_market_news_feed, fetch_open_positions_news, get_news_shield
from news_brain import analyze_news_and_build_radar
from backtest import (
    get_current_top5_allocation,
    run_parameter_heatmap,
    run_portfolio_backtest,
    run_walk_forward_validation,
)
from data_feed import (
    BENCHMARK_TICKER,
    CRYPTO_BENCHMARK,
    DEFAULT_COMMODITIES_GLOBAL_WATCHLIST,
    DEFAULT_CRYPTO_WATCHLIST,
    GLOBAL_BENCHMARK,
    DEFAULT_WATCHLIST,
    BrokerBridge,
    fetch_ohlcv,
    generate_demo_ohlcv,
    get_sector,
    load_watchlist_data,
    safe_float,
)
try:
    from data_feed import get_last_data_source
except ImportError:
    def get_last_data_source() -> str:
        return "yfinance (Default)"
from risk import (
    RiskConfig,
    calculate_position_size,
    compute_portfolio_heat,
    compute_sector_exposure,
    evaluate_trade_gate,
    run_block_bootstrap_mc,
)
from scanner import (
    add_indicators,
    check_nifty_regime,
    detect_fvg_zones,
    detect_market_gaps,
    compute_sector_strength,
    scan_watchlist,
)


# ============================================================================
# SQLite Paper Trading Storage (Tab 5)
# ============================================================================
DB_PATH = "maddy_paper_trades.db"


def init_paper_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                sector TEXT NOT NULL,
                setup TEXT,
                entry_date TEXT NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                target REAL NOT NULL,
                qty REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN',
                exit_date TEXT,
                exit_price REAL,
                realized_pnl REAL DEFAULT 0.0,
                net_pnl_pct REAL DEFAULT 0.0,
                result TEXT DEFAULT 'OPEN'
            )
            """
        )
        for col_sql in (
            "ALTER TABLE paper_trades ADD COLUMN net_pnl_pct REAL DEFAULT 0.0",
            "ALTER TABLE paper_trades ADD COLUMN result TEXT DEFAULT 'OPEN'",
        ):
            try:
                conn.execute(col_sql)
            except sqlite3.OperationalError:
                pass
        conn.commit()


def load_paper_trades() -> pd.DataFrame:
    init_paper_db()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM paper_trades ORDER BY id DESC", conn)



def jump_to_chart(ticker: str) -> None:
    st.session_state["_pending_chart_symbol"] = ticker
    st.session_state["_jump_to_chart_tab"] = True
    st.rerun()






def render_tradingview_lightweight_chart(
    df_chart: pd.DataFrame,
    show_ema: bool = True,
    show_vol: bool = True,
    trade_level: Optional[Dict[str, Any]] = None,
    height: int = 440,
) -> None:
    """Render 60fps TradingView Lightweight Charts (pinch-zoom, smooth touch pan, auto Y-axis, EMA20/50, Volume, Entry/SL/TP)."""
    if df_chart is None or df_chart.empty:
        return
    candles, ema20_pts, ema50_pts, vol_pts = [], [], [], []
    for dt_idx, r in df_chart.iterrows():
        t_str = pd.Timestamp(dt_idx).strftime("%Y-%m-%d")
        o, h, l, c = safe_float(r["Open"]), safe_float(r["High"]), safe_float(r["Low"]), safe_float(r["Close"])
        v = safe_float(r.get("Volume", 0.0))
        candles.append({"time": t_str, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2)})
        if pd.notna(r.get("EMA20")):
            ema20_pts.append({"time": t_str, "value": round(safe_float(r["EMA20"]), 2)})
        if pd.notna(r.get("EMA50")):
            ema50_pts.append({"time": t_str, "value": round(safe_float(r["EMA50"]), 2)})
        vol_pts.append({"time": t_str, "value": round(v, 0), "color": "rgba(38,166,154,0.42)" if c >= o else "rgba(239,83,80,0.42)"})

    lines_js = ""
    if trade_level and trade_level.get("entry", 0) > 0:
        is_op = trade_level.get("mode") == "OPEN"
        e_lbl = "Entry" if is_op else "Plan Entry"
        sl_lbl = "SL" if is_op else "Plan SL"
        tp_lbl = "TP" if is_op else "Plan TP"
        lines_js += f"""
        candleSeries.createPriceLine({{ price: {float(trade_level['entry']):.2f}, color: '#2962ff', lineWidth: 2, lineStyle: 0, axisLabelVisible: true, title: '{e_lbl}' }});
        """
        if trade_level.get("sl", 0) > 0:
            lines_js += f"""
            candleSeries.createPriceLine({{ price: {float(trade_level['sl']):.2f}, color: '#ef5350', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: '{sl_lbl}' }});
            """
        if trade_level.get("tp", 0) > 0:
            lines_js += f"""
            candleSeries.createPriceLine({{ price: {float(trade_level['tp']):.2f}, color: '#26a69a', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: '{tp_lbl}' }});
            """

    html_code = f"""
    <div id="tv_chart_box" style="width:100%;height:{height}px;border-radius:12px;overflow:hidden;border:1px solid #1E3A5F;background:#0B1324;"></div>
    <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
    <script>
      const box = document.getElementById('tv_chart_box');
      const chart = LightweightCharts.createChart(box, {{
        width: box.clientWidth || 360,
        height: {height},
        layout: {{ background: {{ type: 'solid', color: '#0B1324' }}, textColor: '#CBD5E1', fontFamily: 'Inter, sans-serif' }},
        grid: {{ vertLines: {{ color: 'rgba(30, 58, 95, 0.45)' }}, horzLines: {{ color: 'rgba(30, 58, 95, 0.45)' }} }},
        crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal }},
        rightPriceScale: {{ borderColor: '#1E3A5F', autoScale: true }},
        timeScale: {{ borderColor: '#1E3A5F', timeVisible: false }},
        handleScroll: {{ vertTouchDrag: false }},
      }});
      const candleSeries = chart.addCandlestickSeries({{
        upColor: '#26a69a', downColor: '#ef5350', borderVisible: false, wickUpColor: '#26a69a', wickDownColor: '#ef5350'
      }});
      candleSeries.setData({json.dumps(candles)});
      {f"const e20 = chart.addLineSeries({{ color: '#2962ff', lineWidth: 2, priceLineVisible: false }}); e20.setData({json.dumps(ema20_pts)});" if show_ema else ""}
      {f"const e50 = chart.addLineSeries({{ color: '#ff9800', lineWidth: 1.5, lineStyle: 2, priceLineVisible: false }}); e50.setData({json.dumps(ema50_pts)});" if show_ema else ""}
      {f"const volS = chart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: '' }}); volS.priceScale().applyOptions({{ scaleMargins: {{ top: 0.80, bottom: 0 }} }}); volS.setData({json.dumps(vol_pts)});" if show_vol else ""}
      {lines_js}
      chart.timeScale().fitContent();
      new ResizeObserver(entries => {{
        if (entries.length && entries[0].contentRect.width > 0) {{
          chart.applyOptions({{ width: entries[0].contentRect.width }});
        }}
      }}).observe(box);
    </script>
    """
    components.html(html_code, height=height + 12)

def build_svg_sparkline(prices: List[float], color: str, uid: str) -> str:
    """Build a crisp glowing SVG area sparkline (Royal Sapphire card style) from recent closing prices."""
    vals = [float(x) for x in prices if x is not None and pd.notna(x)]
    if len(vals) < 2:
        return ""
    w, h = 160, 42
    lo, hi = min(vals), max(vals)
    span = (hi - lo) if (hi - lo) > 1e-9 else 1.0
    pts = []
    for i, v in enumerate(vals):
        x = (i / (len(vals) - 1)) * w
        y = h - 5 - ((v - lo) / span) * (h - 10)
        pts.append((round(x, 1), round(y, 1)))
    line_d = "M " + " L ".join(f"{x},{y}" for x, y in pts)
    area_d = line_d + f" L {w},{h} L 0,{h} Z"
    gid = f"sg_{abs(hash(uid)) % 999999}"
    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:42px;display:block;margin-top:6px;">'
        f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{color}" stop-opacity="0.38"/>'
        f'<stop offset="100%" stop-color="{color}" stop-opacity="0.0"/>'
        f'</linearGradient></defs>'
        f'<path d="{area_d}" fill="url(#{gid})"/>'
        f'<path d="{line_d}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg>'
    )


def _get_admin_pin() -> str:
    try:
        if "ADMIN_PIN" in st.secrets:
            return str(st.secrets["ADMIN_PIN"]).strip()
    except Exception:
        pass
    return os.environ.get("ADMIN_PIN", "").strip()


def style_tradingview(fig: go.Figure, height: int = 440, right_axis: bool = True, show_crosshair: bool = True) -> go.Figure:
    """Apply consistent TradingView Pro Dark styling (#0B1324 canvas, crisp grids, right price axis)."""
    fig.update_layout(
        height=height,
        template="plotly_dark",
        paper_bgcolor="#0B1324",
        plot_bgcolor="#0B1324",
        font=dict(color="#d1d4dc", family="Inter, sans-serif", size=11),
        hovermode="x unified" if show_crosshair else "closest",
        margin=dict(l=10, r=52 if right_axis else 14, t=30, b=14),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
    )
    if show_crosshair:
        fig.update_xaxes(
            gridcolor="#162440",
            showline=True,
            linecolor="#1E3A5F",
            showspikes=True,
            spikemode="across",
            spikecolor="#787b86",
            spikethickness=1,
            spikedash="dash",
        )
        fig.update_yaxes(
            side="right" if right_axis else "left",
            gridcolor="#162440",
            showline=True,
            linecolor="#1E3A5F",
            showspikes=True,
            spikemode="across",
            spikecolor="#787b86",
            spikethickness=1,
            spikedash="dash",
        )
    else:
        fig.update_xaxes(gridcolor="#162440", linecolor="#1E3A5F")
        fig.update_yaxes(gridcolor="#162440", linecolor="#1E3A5F")
    return fig



def _fmt_dmy(val) -> str:
    """Display YYYY-MM-DD [HH:MM] dates as DD/MM/YYYY [HH:MM]."""
    txt = str(val or "").strip()
    if not txt or txt.lower() in ("nan", "nat", "none"):
        return ""
    import re as _re_dt
    return _re_dt.sub(r"\b(\d{4})[-/](\d{2})[-/](\d{2})\b", r"\3/\2/\1", txt)


def add_paper_trade(
    ticker: str,
    sector: str,
    setup: str,
    entry_price: float,
    stop_loss: float,
    target: float,
    qty: float,
) -> None:
    init_paper_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO paper_trades (ticker, sector, setup, entry_date, entry_price, stop_loss, target, qty, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
            """,
            (
                ticker,
                sector,
                setup,
                datetime.now(IST).strftime("%Y-%m-%d %H:%M"),
                round(float(entry_price), 2),
                round(float(stop_loss), 2),
                round(float(target), 2),
                round(float(qty), 4),
            ),
        )
        conn.commit()
    if is_cloud_sync_configured():
        try:
            push_journal_to_github(load_paper_trades())
        except Exception:
            pass


def close_paper_trade(trade_id: int, exit_price: float) -> None:
    init_paper_db()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute("SELECT ticker, entry_price, qty FROM paper_trades WHERE id = ?", (trade_id,))
        row = cur.fetchone()
        if not row:
            return
        ticker, entry_p, qty = str(row[0] or ""), float(row[1]), float(row[2])
        exit_p = float(exit_price)
        bill = compute_indian_delivery_bill(
            entry_price=entry_p,
            exit_price=exit_p,
            qty=qty,
            is_nse=ticker.endswith(".NS"),
        )
        net_pnl = bill["net_in_hand"]
        net_pnl_pct = bill["net_pct"]
        res_lbl = "WIN" if net_pnl > 0 else "LOSS"
        conn.execute(
            """
            UPDATE paper_trades
            SET status = 'CLOSED', exit_date = ?, exit_price = ?, realized_pnl = ?, net_pnl_pct = ?, result = ?
            WHERE id = ?
            """,
            (datetime.now(IST).strftime("%Y-%m-%d %H:%M"), round(exit_p, 2), net_pnl, net_pnl_pct, res_lbl, trade_id),
        )
        conn.commit()
    if is_cloud_sync_configured():
        try:
            push_journal_to_github(load_paper_trades())
        except Exception:
            pass


def reset_paper_db() -> None:
    init_paper_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM paper_trades")
        conn.commit()


def restore_paper_trades_from_df(df: pd.DataFrame) -> int:
    init_paper_db()
    if df is None or df.empty:
        return 0
    cols = [
        "ticker", "sector", "setup", "entry_date", "entry_price",
        "stop_loss", "target", "qty", "status", "exit_date", "exit_price",
        "realized_pnl", "net_pnl_pct", "result",
    ]
    valid = [c for c in cols if c in df.columns]
    if not {"ticker", "entry_price", "qty"}.issubset(set(valid)):
        return 0
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM paper_trades")
        placeholders = ",".join(["?"] * len(valid))
        col_sql = ",".join(valid)
        for _, r in df.iterrows():
            vals = [None if pd.isna(r[c]) else r[c] for c in valid]
            conn.execute(f"INSERT INTO paper_trades ({col_sql}) VALUES ({placeholders})", vals)
        conn.commit()
    return len(df)


# ============================================================================
# Page Setup & Mobile-Friendly Styling
# ============================================================================
_LOGO_FILE = "logo.png" if os.path.exists("logo.png") else "📈"
st.set_page_config(
    page_title="Maddy AI — Personal Quant Terminal",
    page_icon=_LOGO_FILE,
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

      /* Clean Modern Fintech Typography (Inter UI + JetBrains Mono numbers) */
      .stApp, p, h1, h2, h3, h4, h5, h6, input, select, textarea, label,
      div[data-testid="stMetricLabel"],
      div[data-testid="stMarkdownContainer"] p,
      div[data-testid="stMarkdownContainer"] li,
      div[data-testid="stCaptionContainer"],
      button {
        font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
      }
      div[data-testid="stMetricValue"], code, pre {
        font-family: 'JetBrains Mono', ui-monospace, monospace !important;
      }
      /* Protect Streamlit Material Symbols / Icons */
      [data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded,
      span[class*="material"] {
        font-family: "Material Symbols Rounded", "Material Icons" !important;
      }

      /* Full-Screen Clean Dark Theme (BHIM / Modern Fintech Style) */
      .stApp {
        background: #070B14 !important;
        color: #F1F5F9 !important;
      }
      footer, #MainMenu, div[data-testid="stDecoration"] {
        display: none !important;
      }
      header[data-testid="stHeader"] {
        background: rgba(7, 11, 20, 0.90) !important;
        backdrop-filter: blur(10px) !important;
        -webkit-backdrop-filter: blur(10px) !important;
      }
      section[data-testid="stSidebar"] {
        background: #0B1220 !important;
        border-right: 1px solid #1E2D48 !important;
      }
      .block-container {
        width: 100% !important;
        max-width: 100% !important;
        padding-top: 2.8rem !important;
        padding-bottom: 5.5rem !important;
        padding-left: max(0.85rem, env(safe-area-inset-left)) !important;
        padding-right: max(0.85rem, env(safe-area-inset-right)) !important;
      }

      /* Clean Sticky Bottom Navigation Bar (Full-Width App Feel) */
      div[data-testid="stTabs"] > div:first-child {
        position: fixed !important;
        bottom: 0 !important;
        left: 0 !important;
        right: 0 !important;
        z-index: 999 !important;
        background: rgba(8, 13, 24, 0.95) !important;
        backdrop-filter: blur(14px) !important;
        -webkit-backdrop-filter: blur(14px) !important;
        border-top: 1px solid #1E2D48 !important;
        padding: 6px 8px calc(8px + env(safe-area-inset-bottom)) 8px !important;
        box-shadow: 0 -6px 20px rgba(0, 0, 0, 0.45) !important;
      }
      div[data-testid="stTabs"] [role="tablist"] {
        display: flex !important;
        justify-content: space-around !important;
        overflow-x: auto !important;
        gap: 4px !important;
        scrollbar-width: none !important;
        border-bottom: none !important;
      }
      div[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar { display: none !important; }
      div[data-testid="stTabs"] button[role="tab"],
      button[data-baseweb="tab"] {
        padding: 7px 11px !important;
        border-radius: 12px !important;
        font-size: 11.5px !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        color: #94A3B8 !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        margin: 0 !important;
        transition: all 0.16s ease !important;
      }
      div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
      button[data-baseweb="tab"][aria-selected="true"] {
        color: #60A5FA !important;
        background: rgba(59, 130, 246, 0.16) !important;
        border: 1px solid rgba(59, 130, 246, 0.32) !important;
      }
      div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
      div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none !important;
      }

      /* Crisp Matte KPI Metric Cards */
      div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #131D30 0%, #0F1727 100%) !important;
        border: 1px solid #1E2D48 !important;
        border-radius: 16px !important;
        padding: 13px 14px !important;
        box-shadow: none !important;
      }
      div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-weight: 600 !important;
        font-size: 11.5px !important;
      }
      div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700 !important;
        font-size: clamp(1.05rem, 4.2vw, 1.45rem) !important;
      }
      div[data-testid="stMetricValue"] > div {
        overflow: visible !important;
        text-overflow: clip !important;
      }

      /* Clean Rounded Cards & Expanders */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #101827 !important;
        border: 1px solid #1E2D48 !important;
        border-radius: 16px !important;
        box-shadow: none !important;
      }
      details[data-testid="stExpander"] {
        background: #101827 !important;
        border: 1px solid #1E2D48 !important;
        border-radius: 14px !important;
      }

      /* Clean Pill-Rounded Buttons */
      .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        background: #152138 !important;
        border: 1px solid #283A5C !important;
        color: #F1F5F9 !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all 0.16s ease !important;
        box-shadow: none !important;
      }
      .stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
        border-color: #3B82F6 !important;
        background: rgba(59, 130, 246, 0.22) !important;
      }
      .stButton > button:disabled, .stFormSubmitButton > button:disabled, .stDownloadButton > button:disabled {
        opacity: 0.35 !important;
        background: #0F172A !important;
        border-color: #1E293B !important;
        color: #64748B !important;
        cursor: not-allowed !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

init_paper_db()
if "cloud_journal_checked" not in st.session_state:
    st.session_state["cloud_journal_checked"] = True
    try:
        if is_cloud_sync_configured():
            _cdf, _ = pull_journal_from_github()
            if _cdf is not None and not _cdf.empty:
                restore_paper_trades_from_df(_cdf)
    except Exception:
        pass

# ============================================================================
# Collapsible Sidebar Controls
# ============================================================================
_admin_pin_secret = _get_admin_pin()
is_admin = not bool(_admin_pin_secret)

with st.sidebar:
    st.header("Maddy AI Controls")
    if _admin_pin_secret:
        if "_pending_admin_pin" in st.session_state:
            st.session_state["admin_pin_input"] = st.session_state.pop("_pending_admin_pin")
        _entered_pin = st.text_input("🔒 Admin PIN (Unlock Trade/Alerts)", type="password", key="admin_pin_input")
        if _entered_pin.strip() == _admin_pin_secret:
            is_admin = True
            st.success("🔓 Admin Unlocked")
        else:
            st.caption("👀 View-Only Demo Mode (Buy/Close/Telegram locked)")
    if st.button("Refresh Live Data Now", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    auto_refresh_choice = st.selectbox(
        "Auto-Refresh Interval",
        ["Off", "Every 5 min", "Every 15 min"],
        index=0,
        help="Automatically reloads fresh NSE prices while this tab stays open.",
    )
    use_demo_mode = st.toggle(
        "Offline Demo Data Mode",
        value=False,
        help="Instant synthetic NSE-style candles if live yfinance is slow or unavailable.",
    )
    market_mode = st.selectbox(
        "Market Mode (Multi-Asset Radar)",
        ["NSE Stocks + Metals (₹)", "Crypto 24/7 ($)", "Commodities & Global ($)"],
        index=0,
    )
    is_crypto = "Crypto" in market_mode
    is_global = "Commodities" in market_mode
    allow_frac = is_crypto or is_global
    curr = "$" if (is_crypto or is_global) else "₹"

    if is_crypto:
        bench_ticker = CRYPTO_BENCHMARK
        bench_name = "Bitcoin (BTC-USD)"
        max_atr_pct = 12.0
        default_wl = DEFAULT_CRYPTO_WATCHLIST
        def_cap = 1_000
    elif is_global:
        bench_ticker = GLOBAL_BENCHMARK
        bench_name = "S&P 500 (SPY)"
        max_atr_pct = 6.5
        default_wl = DEFAULT_COMMODITIES_GLOBAL_WATCHLIST
        def_cap = 5_000
    else:
        bench_ticker = BENCHMARK_TICKER
        bench_name = "Nifty 50"
        max_atr_pct = 4.5
        default_wl = DEFAULT_WATCHLIST
        def_cap = 100_000

    capital = st.number_input(
        f"Portfolio Capital ({curr})",
        min_value=100 if allow_frac else 10_000,
        max_value=50_000_000,
        value=def_cap,
        step=500 if allow_frac else 10_000,
        key=f"cap_{market_mode}",
    )
    strategy_mode = st.selectbox(
        "Strategy Engine Mode",
        ["Balanced (Fixed TP)", "Top-5 Momentum Rotation (Monthly Leaders)", "High Win-Rate (Pullback + Partial Lock)", "Alpha Growth (2.2:1 R:R + Chandelier Trail)", "High Accuracy (EMA200 + RSI2 Snapback)"],
        index=0,
        help="Balanced (Fixed TP) stays 100% synced with daily Scan & Paper Trading (+22.66% 3Y backtest). Switch to Top-5 Momentum Rotation (+66.52% 3Y) for monthly rebalancing.",
    )
    risk_per_trade_pct = st.slider(
        "Risk per Trade (%)",
        0.5, 2.5, 1.0, 0.25,
        help="Higher risk proportionally scales stock cap (up to 30%) and portfolio heat (up to 10%) while keeping the 25% Kill-Switch active.",
    )
    top_n_choice = st.selectbox(
        "Rotation Concentration (Top-N)",
        ["Top 5 (Balanced · 20% each)", "Top 3 (High Growth · 33% each)"],
        index=0,
    )
    top_n_val = 3 if "Top 3" in top_n_choice else 5
    sl_mult = st.slider("Stop-Loss ATR Multiplier", 1.0, 3.0, 2.0, 0.1)
    tp_mult = st.slider("Take-Profit ATR Multiplier", 1.5, 6.0, 3.5, 0.25)
    period = st.selectbox("Backtest Window", ["1y", "2y", "3y"], index=2)

    watchlist_text = st.text_area(
        f"{market_mode.split(' (')[0]} Watchlist (1 ticker per line)",
        value="\n".join(default_wl),
        height=170,
        key=f"wl_{market_mode}",
    )
    watchlist = [line.strip().upper() for line in watchlist_text.splitlines() if line.strip()]

    st.divider()
    st.subheader("Live Broker Bridge")
    broker_choice = st.selectbox("Broker Connector", BrokerBridge.SUPPORTED_BROKERS, index=0)
    broker = BrokerBridge(broker_choice)
    b_status = broker.status_summary()
    if b_status["connected"]:
        st.success(b_status["mode"])
    else:
        st.caption(f"**{b_status['mode']}**\n\n{b_status['message']}")

# ============================================================================
# Header & Data Load
# ============================================================================

ist_time = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%d %b %Y · %I:%M %p IST")
st.caption(f"Dual-Engine White-Box Quant Terminal · {market_mode} · Benchmark: {bench_name} · Updated: {ist_time}")

if auto_refresh_choice != "Off":
    refresh_ms = 300_000 if "5" in auto_refresh_choice else 900_000
    components.html(
        f"<script>setTimeout(function(){{ window.parent.location.reload(); }}, {refresh_ms});</script>",
        height=0,
    )

if use_demo_mode:
    nifty_df = generate_demo_ohlcv(bench_ticker, days=380, seed=42)
    stock_data = {t: generate_demo_ohlcv(t, days=380, seed=100 + i) for i, t in enumerate(watchlist)}
else:
    with st.spinner("Loading NSE market data..."):
        nifty_df = fetch_ohlcv(bench_ticker, period=period)
        stock_data = load_watchlist_data(watchlist, period=period)

if nifty_df.empty or not stock_data:
    st.warning("Live NSE data load nahi ho paya. Neeche **Retry Live Data** dabao, ya sidebar khol kar **Offline Demo Data Mode** ON karo.")
    _last_src = get_last_data_source()
    st.caption(f"Last data source tried: `{_last_src}`")
    if st.button("🔄 Retry Live Data", key="empty_data_retry_btn", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.stop()

regime = check_nifty_regime(nifty_df)
eff_stock_cap = min(0.30, 0.20 + max(0.0, risk_per_trade_pct - 1.0) * 0.08)
eff_heat_cap = min(0.10, max(0.05, (risk_per_trade_pct * 4.0) / 100.0))
risk_cfg = RiskConfig(
    risk_per_trade_pct=risk_per_trade_pct / 100.0,
    max_stock_alloc_pct=eff_stock_cap,
    max_portfolio_heat_pct=eff_heat_cap,
)

# Run backtest once per parameter set so Tab 2, Tab 3, Tab 4 share grounded results
@st.cache_data(ttl=1800, show_spinner=False)
def _cached_run_backtest(
    _cache_key: tuple,
    _stock_data: Dict[str, pd.DataFrame],
    _nifty_df: pd.DataFrame,
    _capital: float,
    _sl_mult: float,
    _tp_mult: float,
    _strategy_mode: str,
    _eff_stock_cap: float,
    _eff_heat_cap: float,
    _risk_pct: float,
    _max_atr_pct: float,
    _allow_frac: bool,
    _top_n: int,
):
    _rc = RiskConfig(
        risk_per_trade_pct=_risk_pct / 100.0,
        max_stock_alloc_pct=_eff_stock_cap,
        max_portfolio_heat_pct=_eff_heat_cap,
    )
    return run_portfolio_backtest(
        stock_data=_stock_data,
        nifty_df=_nifty_df,
        initial_capital=_capital,
        sl_mult=_sl_mult,
        tp_mult=_tp_mult,
        strategy_mode=_strategy_mode,
        risk_config=_rc,
        max_atr_pct=_max_atr_pct,
        allow_fractional=_allow_frac,
        top_n=_top_n,
    )

_bt_last_dt = str(nifty_df.index[-1]) if not nifty_df.empty else "none"
_bt_key = (
    tuple(sorted(stock_data.keys())),
    _bt_last_dt,
    float(capital),
    float(sl_mult),
    float(tp_mult),
    str(strategy_mode),
    float(eff_stock_cap),
    float(eff_heat_cap),
    float(risk_per_trade_pct),
    float(max_atr_pct),
    bool(allow_frac),
    int(top_n_val),
    bool(use_demo_mode),
)
bt_results = _cached_run_backtest(
    _bt_key,
    stock_data,
    nifty_df,
    float(capital),
    float(sl_mult),
    float(tp_mult),
    str(strategy_mode),
    float(eff_stock_cap),
    float(eff_heat_cap),
    float(risk_per_trade_pct),
    float(max_atr_pct),
    bool(allow_frac),
    int(top_n_val),
)

# Pre-compute Market Mood once so header 🔔 popover & all tabs share it
mood = compute_market_mood(
    stock_data=stock_data,
    bench_df=nifty_df,
    is_nse=(not is_crypto and not is_global),
    use_demo_mode=use_demo_mode,
)

# ============================================================================
# v2.1 Mobile Glass Top Action Bar (🔔 Notifications + ⚙️ Quick Settings)
# ============================================================================
_hdr_c1, _hdr_c2, _hdr_c3 = st.columns([5, 1, 1], vertical_alignment="center")
with _hdr_c1:
    _hdr_col = "#10B981" if regime.get("is_bullish") else "#F43F5E"
    _hdr_txt = "Dual Setup · BULLISH" if regime.get("is_bullish") else "Cash Safe · BEARISH"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0;">'
        f'<span style="font-size:18px;font-weight:800;color:#FFFFFF;letter-spacing:-0.3px;">Maddy <span style="color:#60A5FA;">AI</span></span>'
        f'<span style="font-size:11px;font-weight:700;color:{_hdr_col};background:{_hdr_col}1f;border:1px solid {_hdr_col}66;padding:2px 9px;border-radius:999px;">● {_hdr_txt}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
with _hdr_c2:
    with st.popover("🔔", use_container_width=True):
        st.markdown("**🔔 Notifications & Schedules**")
        _nt_df = load_paper_trades()
        if _nt_df is not None and not _nt_df.empty:
            _recent_closed = _nt_df[_nt_df["status"].astype(str).str.upper() == "CLOSED"].head(3)
            if not _recent_closed.empty:
                st.caption("Recent Auto-GTT / Closed Trades")
                for _, _nr in _recent_closed.iterrows():
                    _npnl = float(_nr.get("realized_pnl", 0.0) or 0.0)
                    _nicon = "🟢" if _npnl >= 0 else "🔴"
                    st.markdown(f"{_nicon} **{_nr['ticker']}** — ₹{_npnl:+,.2f} ({_nr.get('result', 'CLOSED')})")
        st.divider()
        st.caption("IST Auto-Pilot Schedules")
        st.markdown(
            "- **Daily Balanced Scan:** 3:10 PM IST (Mon–Fri)\n"
            "- **Top-5 Momentum Rebalance:** 1st · 9:15 AM IST\n"
            "- **Weekly Report Card:** Sunday · 10:00 AM IST"
        )
        if regime.get("is_bullish"):
            st.success(f"MMI {mood.get('score', 50)}/100 ({mood.get('zone', 'Neutral')})")
        else:
            st.warning(f"Bearish Regime · MMI {mood.get('score', 50)}/100 — Cash Safe")
with _hdr_c3:
    with st.popover("⚙️", use_container_width=True):
        st.markdown("**⚙️ Maddy AI Settings**")
        if _admin_pin_secret:
            _pop_pin = st.text_input(
                "🔒 Admin PIN",
                type="password",
                value=st.session_state.get("admin_pin_input", ""),
                key="hdr_admin_pin_input",
                placeholder="Enter PIN to unlock trades",
            )
            if _pop_pin and _pop_pin != st.session_state.get("admin_pin_input", ""):
                st.session_state["_pending_admin_pin"] = _pop_pin
                st.rerun()
            if is_admin:
                st.success("🔓 Admin Unlocked")
            else:
                st.caption("👀 View-Only Mode")
        st.markdown(
            f"- **Market:** `{market_mode}`\n"
            f"- **Capital:** `{curr}{capital:,.0f}`\n"
            f"- **Risk / Trade:** `{risk_per_trade_pct:.2f}%`\n"
            f"- **Strategy:** `{strategy_mode.split(' (')[0]}`\n"
            f"- **Backtest Window:** `{period.upper()}`"
        )
        if st.button("🔄 Refresh Live Data", key="hdr_refresh_btn", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption("Advanced watchlist / SL-TP sliders: top-left `>>` menu.")

# ============================================================================
# 5-Tab Dashboard Layout
# ============================================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    ["🎯 Scan", "📊 Chart", "📈 Test", "🧪 Lab", "💼 Paper", "📰 News", "🤖 AI"]
)

# ----------------------------------------------------------------------------
# TAB 1: LIVE COMMAND CENTER (DAILY SCANNER)
# ----------------------------------------------------------------------------
with tab1:
    if regime["is_bullish"]:
        st.success(
            f"**{bench_name} Regime: {regime['label']}** | Close: {regime['close']:,.2f} | EMA20: {regime['ema20']:,.2f} | EMA50: {regime['ema50']:,.2f}"
        )
    else:
        st.error(
            f"**{bench_name} Regime: {regime['label']}** | Close: {regime['close']:,.2f} | EMA20: {regime['ema20']:,.2f} | EMA50: {regime['ema50']:,.2f}"
        )

    # Market Mood Meter (0-100) + Market Breadth Card (pre-computed above header)
    br = mood["breadth"]
    # Tickertape-Style Semi-Circle Market Mood Index (MMI) Card
    import math as _math
    _sc = mood["score"]
    _angle_deg = 180.0 - (_sc / 100.0) * 180.0
    _rad = _math.radians(_angle_deg)
    _nx = 150 + 82 * _math.cos(_rad)
    _ny = 140 - 82 * _math.sin(_rad)
    _vix_pill = f"India VIX: <b>{mood['vix']}</b>" if mood.get("vix") else "Vol: <b>Active</b>"
    _gold_pill = f"Gold vs Bench: <b>{mood['gold_rel']:+.1f}%</b>" if mood.get("gold_rel") is not None else "Gold: <b>N/A</b>"

    # Compute quick live equity snapshot for the Royal Sapphire Hero Glass Card
    _hero_df = load_paper_trades()
    _h_real = safe_float(_hero_df[_hero_df["status"] == "CLOSED"]["realized_pnl"].sum()) if not _hero_df.empty else 0.0
    _h_unreal = 0.0
    if not _hero_df.empty:
        for _, _hr in _hero_df[_hero_df["status"] == "OPEN"].iterrows():
            _ht = str(_hr["ticker"])
            _h_ltp = safe_float(stock_data[_ht]["Close"].iloc[-1]) if (_ht in stock_data and not stock_data[_ht].empty) else float(_hr["entry_price"])
            _h_unreal += (_h_ltp - float(_hr["entry_price"])) * float(_hr["qty"])
    _h_eq = float(capital) + _h_real + _h_unreal
    _h_pnl = _h_real + _h_unreal
    _h_pct = (_h_pnl / float(capital) * 100.0) if float(capital) > 0 else 0.0
    _h_pcol = "#10B981" if _h_pnl >= 0 else "#F43F5E"
    _h_psign = "+" if _h_pnl >= 0 else "-"
    _h_pstr = f"{_h_psign}{curr}{abs(_h_pnl):,.2f} ({_h_pct:+.2f}%)"

    # Glowing Sapphire Arc progress math (semi-circle radius 62, length ~194.8)
    _arc_len = 194.8
    _arc_fill = max(8.0, min(_arc_len, (_sc / 100.0) * _arc_len))
    _ang_h = _math.radians(180.0 - (_sc / 100.0) * 180.0)
    _hnx = 90 + 46 * _math.cos(_ang_h)
    _hny = 84 - 46 * _math.sin(_ang_h)

    m_col1, m_col2 = st.columns([1.35, 1])
    with m_col1:
        st.markdown(
            f"""
            <div style="background:linear-gradient(135deg, rgba(29, 78, 216, 0.24) 0%, rgba(15, 26, 52, 0.78) 55%, rgba(9, 15, 30, 0.90) 100%);border:1px solid rgba(59, 130, 246, 0.38);border-radius:18px;padding:16px 18px;box-shadow:0 12px 32px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(147, 197, 253, 0.22);color:#E6EDF7;font-family:Inter,sans-serif;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
                <div style="flex:1;min-width:140px;">
                  <div style="font-size:12px;font-weight:600;color:#93C5FD;letter-spacing:0.4px;text-transform:uppercase;">Total Equity</div>
                  <div style="font-size:30px;font-weight:800;color:#FFFFFF;letter-spacing:-0.5px;margin:2px 0 8px 0;">{curr}{_h_eq:,.0f}</div>
                  <span style="display:inline-block;font-size:12px;font-weight:700;color:{_h_pcol};background:{_h_pcol}22;border:1px solid {_h_pcol}55;padding:4px 11px;border-radius:999px;">{_h_pstr}</span>
                </div>
                <div style="text-align:center;min-width:145px;">
                  <svg viewBox="0 0 180 100" style="width:155px;height:auto;display:block;margin:0 auto;">
                    <defs>
                      <linearGradient id="sapArc" x1="0%" y1="0%" x2="100%" y2="0%">
                        <stop offset="0%" stop-color="#2563EB"/>
                        <stop offset="60%" stop-color="#38BDF8"/>
                        <stop offset="100%" stop-color="#93C5FD"/>
                      </linearGradient>
                    </defs>
                    <path d="M 28 84 A 62 62 0 0 1 152 84" fill="none" stroke="rgba(148, 163, 184, 0.18)" stroke-width="14" stroke-linecap="round"/>
                    <path d="M 28 84 A 62 62 0 0 1 152 84" fill="none" stroke="url(#sapArc)" stroke-width="14" stroke-linecap="round" stroke-dasharray="{_arc_fill:.1f} {_arc_len:.1f}"/>
                    <line x1="90" y1="84" x2="{_hnx:.1f}" y2="{_hny:.1f}" stroke="#FFFFFF" stroke-width="3.2" stroke-linecap="round"/>
                    <circle cx="90" cy="84" r="6" fill="#60A5FA" stroke="#FFFFFF" stroke-width="2"/>
                  </svg>
                  <div style="font-size:13px;font-weight:700;color:#E6EDF7;margin-top:-2px;">{_sc} · <span style="color:{mood['color']};">{mood['zone']}</span></div>
                </div>
              </div>
              <div style="display:flex;flex-wrap:wrap;gap:6px;font-size:11px;color:#CBD5E1;margin-top:12px;padding-top:10px;border-top:1px solid rgba(59, 130, 246, 0.22);">
                <span style="background:rgba(30, 58, 95, 0.55);border:1px solid rgba(59,130,246,0.22);padding:3px 9px;border-radius:8px;">Breadth: <b>{br['pct_ema50']}%</b></span>
                <span style="background:rgba(30, 58, 95, 0.55);border:1px solid rgba(59,130,246,0.22);padding:3px 9px;border-radius:8px;">Momentum: <b>{mood.get('mom_score', 50)}</b></span>
                <span style="background:rgba(30, 58, 95, 0.55);border:1px solid rgba(59,130,246,0.22);padding:3px 9px;border-radius:8px;">{_vix_pill}</span>
                <span style="background:rgba(30, 58, 95, 0.55);border:1px solid rgba(59,130,246,0.22);padding:3px 9px;border-radius:8px;">{_gold_pill}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_col2:
        with st.container(border=True):
            st.markdown("#### Market Breadth (Asli Tezi)")
            st.metric(
                "Assets Above EMA50",
                f"{br['above_ema50']} / {br['total']} ({br['pct_ema50']}%)",
                br["label"],
            )
            st.progress(min(1.0, br["pct_ema50"] / 100.0))
            st.caption(mood["tip"])

        # Upgrade #2: This Month's Top-5 Momentum Action Card (100% synced with Tab 3)
    top5_plan = get_current_top5_allocation(
        stock_data=stock_data,
        nifty_df=nifty_df,
        capital=float(capital),
        allow_fractional=allow_frac,
        top_n=top_n_val,
    )
    _top5_badge = "🛡️ Bear Shield" if top5_plan["shield_active"] else f"{len(top5_plan['table'])} Leaders Ready"
    with st.expander(f"🏆 This Month's Top-{top_n_val} Portfolio Action Plan ({_top5_badge}) · Tap to open", expanded=False):
        if top5_plan["shield_active"]:
            st.warning(f"**Status:** {top5_plan['mode']}")
        else:
            st.success(f"**Status:** {top5_plan['mode']}")
        if not top5_plan["table"].empty:
            st.dataframe(top5_plan["table"], width="stretch", hide_index=True)
            st.caption(f"Monthly Rebalance Guide: Allocate {curr}{float(capital)*(1.0/top_n_val):,.0f} ({int(100/top_n_val)}%) per leader · Daily Emergency Stop at -10%.")
        else:
            st.info("No active Top-5 allocations right now — keep capital protected in Cash.")

    scan_df = scan_watchlist(
        stock_data=stock_data,
        sl_mult=sl_mult,
        tp_mult=tp_mult,
        regime_bullish=regime["is_bullish"],
        nifty_roc20=regime.get("roc20", 0.0),
        max_atr_pct=max_atr_pct,
    )

    if not scan_df.empty:
        scan_df["Qty (1% Risk)"] = scan_df.apply(
            lambda r: calculate_position_size(float(capital), r["Entry"], r["StopLoss"], risk_cfg, allow_fractional=allow_frac)
            if r["Status"] == "READY"
            else 0,
            axis=1,
        )

        # v2.2 Mobile-First Live Swing Flow-Map (replaces cramped horizontal table)
        import json as _json_fm
        _fm_rows = []
        _fm_bull_n = 0
        _fm_bear_n = 0
        for _, _fr in scan_df.iterrows():
            _ft = str(_fr.get("Ticker", "")).strip()
            _rs_v = safe_float(_fr.get("RS_vs_Bench", _fr.get("RS_vs_Nifty", 0.0)))
            _is_bull_f = _rs_v > 0
            if _is_bull_f:
                _fm_bull_n += 1
            else:
                _fm_bear_n += 1
            _f_df = stock_data.get(_ft)
            _spark_pts = []
            _ltp_v = safe_float(_fr.get("Entry", 0.0))
            if _f_df is not None and not _f_df.empty and "Close" in _f_df.columns:
                _tail = _f_df["Close"].dropna().tail(10).tolist()
                _spark_pts = [round(float(x), 2) for x in _tail]
                if _tail:
                    _ltp_v = float(_tail[-1])
            _fm_rows.append({
                "t": _ft,
                "lbl": _ft.replace(".NS", ""),
                "sec": str(_fr.get("Sector", "")),
                "bull": _is_bull_f,
                "rs": round(_rs_v, 2),
                "sc": int(safe_float(_fr.get("Score", 0))),
                "adx": round(safe_float(_fr.get("ADX14", 0.0)), 1),
                "rsi": round(safe_float(_fr.get("RSI14", 50.0)), 1),
                "st": str(_fr.get("Status", "")),
                "setup": str(_fr.get("Setup", "")),
                "price": round(_ltp_v, 2),
                "sl": round(safe_float(_fr.get("StopLoss", 0.0)), 2),
                "tp": round(safe_float(_fr.get("Target", 0.0)), 2),
                "spark": _spark_pts,
            })

        # Keep top 8 bullish + top 6 bearish for clean phone cards, full counts in hub
        _fm_bull_top = sorted([x for x in _fm_rows if x["bull"]], key=lambda x: x["rs"], reverse=True)[:8]
        _fm_bear_top = sorted([x for x in _fm_rows if not x["bull"]], key=lambda x: x["rs"])[:6]
        _fm_display = _fm_bull_top + _fm_bear_top
        _fm_json = _json_fm.dumps(_fm_display).replace("</", "<\/")
        _fm_b_svg_items = _fm_bull_top[:5]
        _fm_r_svg_items = _fm_bear_top[:5]

        def _svg_lbl(items, x_pos, anchor, color, ys):
            out = []
            for idx_s, it_s in enumerate(items):
                if idx_s >= len(ys):
                    break
                out.append(
                    f'<text x="{x_pos}" y="{ys[idx_s]}" text-anchor="{anchor}" fill="{color}" font-size="8.5" font-weight="700">'
                    f'{it_s["lbl"]} {it_s["rs"]:+.1f}%</text>'
                )
            return "".join(out)

        _ys_l = [10, 29, 48, 67, 88]
        _ys_r = [12, 32, 52, 72, 92]
        _total_assets = max(1, _fm_bull_n + _fm_bear_n)
        _bull_h = max(12, min(72, int(round(84 * (_fm_bull_n / _total_assets)))))
        _bear_h = max(12, 84 - _bull_h)

        _fm_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700;800&display=swap" rel="stylesheet"><style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:'JetBrains Mono','Inter',monospace;-webkit-tap-highlight-color:transparent;}}
body{{background:transparent;color:#E6EDF7;padding:2px 0 6px;}}
.hub{{background:linear-gradient(160deg,rgba(15,26,48,0.92),rgba(7,12,23,0.96));border:1px solid rgba(59,130,246,0.28);border-radius:14px;padding:10px 10px 8px;}}
.top-row{{display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:800;margin-bottom:4px;}}
.b-txt{{color:#34D399;}} .r-txt{{color:#FB7185;}} .c-txt{{color:#94A3B8;font-size:9.5px;}}
.line{{stroke-dasharray:6 4;animation:d 18s linear infinite;}} @keyframes d{{to{{stroke-dashoffset:-100;}}}}
.pills{{display:flex;gap:6px;margin:10px 0 8px;flex-wrap:wrap;}}
.pill{{padding:5px 11px;border-radius:999px;font-size:11px;font-weight:700;background:#0F172A;border:1px solid rgba(148,163,184,0.26);color:#94A3B8;cursor:pointer;}}
.pill.on-all{{background:rgba(59,130,246,0.22);border-color:#60A5FA;color:#DBEAFE;}}
.pill.on-bull{{background:rgba(16,185,129,0.2);border-color:#34D399;color:#6EE7B7;}}
.pill.on-bear{{background:rgba(244,63,94,0.2);border-color:#FB7185;color:#FDA4AF;}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px;}}
.card{{border-radius:12px;padding:9px 10px;cursor:pointer;transition:transform .12s;}}
.card:active{{transform:scale(0.97);}}
.cb{{background:linear-gradient(145deg,rgba(6,78,59,0.34),rgba(7,18,28,0.92));border:1px solid rgba(16,185,129,0.42);}}
.cr{{background:linear-gradient(145deg,rgba(136,19,55,0.28),rgba(18,9,18,0.92));border:1px solid rgba(244,63,94,0.38);}}
.ctop{{display:flex;justify-content:space-between;align-items:flex-start;gap:4px;}}
.sym{{font-size:11.5px;font-weight:800;color:#fff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
.sub{{font-size:9.5px;color:#94A3B8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
.rs{{font-size:9.5px;font-weight:800;padding:1px 6px;border-radius:999px;flex-shrink:0;}}
.rsb{{background:rgba(16,185,129,0.2);color:#6EE7B7;}} .rsr{{background:rgba(244,63,94,0.2);color:#FDA4AF;}}
.bot{{display:flex;justify-content:space-between;font-size:10px;margin-top:3px;color:#CBD5E1;font-weight:600;}}
.modal{{display:none;margin-top:8px;border-radius:12px;padding:11px;background:#0D182E;border:1px solid rgba(96,165,250,0.5);}}
.modal.open{{display:block;}}
</style></head><body>
<div class="hub">
  <div class="top-row"><span class="b-txt">🟢 BULLISH RS: {_fm_bull_n}</span><span class="c-txt">{len(_fm_rows)} ASSETS HUB</span><span class="r-txt">WEAK RS: {_fm_bear_n} 🔴</span></div>
  <svg viewBox="0 0 360 104" width="100%" height="96">
    <defs>
      <linearGradient id="gb" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#38BDF8" stop-opacity="0.7"/><stop offset="100%" stop-color="#10B981"/></linearGradient>
      <linearGradient id="gr" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#38BDF8" stop-opacity="0.7"/><stop offset="100%" stop-color="#F43F5E"/></linearGradient>
    </defs>
    <rect x="173" y="8" width="14" height="88" rx="7" fill="#0F172A" stroke="#38BDF8" stroke-width="1"/>
    <rect x="175" y="10" width="10" height="{_bull_h}" rx="5" fill="#10B981"/>
    <rect x="175" y="{10 + _bull_h + 2}" width="10" height="{max(4, _bear_h - 2)}" rx="5" fill="#F43F5E"/>
    <path class="line" d="M173,16 C125,16 115,12 72,12" stroke="url(#gb)" stroke-width="2" fill="none"/>
    <path class="line" d="M173,26 C125,26 115,31 72,31" stroke="url(#gb)" stroke-width="1.7" fill="none"/>
    <path class="line" d="M173,36 C125,36 115,50 72,50" stroke="url(#gb)" stroke-width="1.4" fill="none"/>
    <path class="line" d="M173,46 C125,46 115,69 72,69" stroke="url(#gb)" stroke-width="1.2" fill="none"/>
    <path class="line" d="M173,54 C125,54 115,89 72,89" stroke="url(#gb)" stroke-width="1.0" fill="none" opacity="0.7"/>
    <path class="line" d="M187,60 C235,60 245,14 288,14" stroke="url(#gr)" stroke-width="2" fill="none"/>
    <path class="line" d="M187,68 C235,68 245,34 288,34" stroke="url(#gr)" stroke-width="1.7" fill="none"/>
    <path class="line" d="M187,76 C235,76 245,54 288,54" stroke="url(#gr)" stroke-width="1.4" fill="none"/>
    <path class="line" d="M187,84 C235,84 245,74 288,74" stroke="url(#gr)" stroke-width="1.2" fill="none"/>
    <path class="line" d="M187,92 C235,92 245,93 288,93" stroke="url(#gr)" stroke-width="1.0" fill="none" opacity="0.7"/>
    {_svg_lbl(_fm_b_svg_items, 4, "start", "#6EE7B7", _ys_l)}
    {_svg_lbl(_fm_r_svg_items, 356, "end", "#FDA4AF", _ys_r)}
  </svg>
</div>
<div id="detail" class="modal"></div>
<div class="pills">
  <button class="pill on-all" onclick="setF('all',this)">All ({len(_fm_display)})</button>
  <button class="pill" onclick="setF('bull',this)">🟢 Strong ({len(_fm_bull_top)})</button>
  <button class="pill" onclick="setF('bear',this)">🔴 Weak ({len(_fm_bear_top)})</button>
</div>
<div id="grid" class="grid"></div>
<script>
const DATA={_fm_json};
const CURR="{curr}";
let FLT="all";
function spk(v,b){{if(!v||v.length<2)return"";const mn=Math.min(...v),mx=Math.max(...v),col=b?"#10B981":"#F43F5E";const p=v.map((x,i)=>`${{(i/(v.length-1))*80}},${{22-((x-mn)/Math.max(0.01,mx-mn))*18}}`).join(" ");return`<svg viewBox="0 0 80 24" width="100%" height="22" style="margin-top:4px;"><polyline fill="none" stroke="${{col}}" stroke-width="2" stroke-linecap="round" points="${{p}}"/></svg>`;}}
function showD(t){{const s=DATA.find(x=>x.t===t);if(!s)return;const m=document.getElementById("detail");m.className="modal open";const col=s.bull?"#34D399":"#FB7185";m.innerHTML=`<div style="display:flex;justify-content:space-between;align-items:center;"><div><b style="font-size:14px;color:#fff;">${{s.t}}</b> <span style="font-size:10px;color:${{col}};font-weight:800;">${{s.rs>=0?"+":""}}${{s.rs}}% RS</span><div style="font-size:10px;color:#94A3B8;">${{s.sec}} · Score ${{s.sc}}/100 · ${{s.st}}</div></div><button onclick="document.getElementById('detail').className='modal'" style="background:#1E293B;color:#fff;border:none;border-radius:99px;width:24px;height:24px;cursor:pointer;font-weight:700;">✕</button></div><div style="display:flex;justify-content:space-between;font-size:11px;margin-top:8px;padding-top:7px;border-top:1px solid rgba(148,163,184,0.16);"><span>LTP <b>${{CURR}}${{s.price.toLocaleString()}}</b></span><span>ADX <b>${{s.adx}}</b> · RSI <b>${{s.rsi}}</b></span></div><div style="font-size:10.5px;color:#CBD5E1;margin-top:5px;">Setup: <b>${{s.setup}}</b></div><div style="font-size:11px;margin-top:4px;"><span style="color:#FB7185;font-weight:700;">SL ${{CURR}}${{s.sl.toLocaleString()}}</span> · <span style="color:#34D399;font-weight:700;">TP ${{CURR}}${{s.tp.toLocaleString()}}</span></div><div style="display:flex;gap:8px;margin-top:9px;"><a href="https://in.tradingview.com/chart/?symbol=${{s.t.endsWith('.NS')?'NSE:'+s.t.slice(0,-3).replace(/[&-]/g,'_'):(s.t==='^NSEI'?'NSE:NIFTY':(s.t==='^NSEBANK'?'NSE:BANKNIFTY':s.t))}}" target="_blank" rel="noopener noreferrer" style="flex:1;text-align:center;text-decoration:none;background:#1E293B;border:1px solid rgba(56,189,248,0.45);color:#E0F2FE;padding:6px 8px;border-radius:8px;font-size:10.5px;font-weight:700;">📈 TradingView</a><a href="https://angelone.onelink.me/" target="_blank" rel="noopener noreferrer" style="flex:1;text-align:center;text-decoration:none;background:#1E293B;border:1px solid rgba(52,211,153,0.45);color:#D1FAE5;padding:6px 8px;border-radius:8px;font-size:10.5px;font-weight:700;">🏦 Angel One</a></div>`;}}
function draw(){{const lst=DATA.filter(x=>FLT==="all"||(FLT==="bull"?x.bull:!x.bull));document.getElementById("grid").innerHTML=lst.map(s=>`<div class="card ${{s.bull?'cb':'cr'}}" onclick="showD('${{s.t}}')"><div class="ctop"><div style="min-width:0;"><div class="sym">${{s.lbl}}</div><div class="sub">${{s.sec}} · Sc ${{s.sc}}</div></div><span class="rs ${{s.bull?'rsb':'rsr'}}">${{s.rs>=0?'+':''}}${{s.rs.toFixed(1)}}%</span></div>${{spk(s.spark,s.bull)}}<div class="bot"><span>${{CURR}}${{s.price.toLocaleString()}}</span><span>ADX ${{s.adx}}</span></div></div>`).join("");}}
function setF(f,btn){{FLT=f;document.querySelectorAll('.pill').forEach(b=>b.className='pill');btn.className='pill on-'+f;draw();}}
draw();
</script></body></html>"""

        st.subheader("Swing Flow-Map (Live Signal Radar)")
        st.caption("Kisi bhi stock card par tap karke instant **SL / TP / Score / ADX** dekhein.")
        components.html(_fm_html, height=660, scrolling=True)

        with st.expander(f"📋 Full Raw Signal Table ({len(scan_df)} Assets) · Tap to open", expanded=False):
            st.caption("Kisi bhi row par tap karein — seedha Smart Chart mein khulega.")
            _tbl_evt = st.dataframe(
                scan_df,
                width="stretch",
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="scan_table_sel",
            )
            _sel_rows = _tbl_evt.selection.rows if (_tbl_evt and hasattr(_tbl_evt, "selection")) else []
            if _sel_rows:
                _picked_t = str(scan_df.iloc[_sel_rows[0]]["Ticker"])
                if st.session_state.get("_last_table_picked") != _picked_t:
                    st.session_state["_last_table_picked"] = _picked_t
                    jump_to_chart(_picked_t)

        # Upgrade #2: Sector Strength Radar (Top-Down Filter)
        sec_df = compute_sector_strength(scan_df)
        if not sec_df.empty:
            with st.expander("Sector Strength Radar (Top-Down Market Leaders)", expanded=True):
                bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in sec_df["Avg_RS%"]]
                fig_sec = go.Figure(
                    go.Bar(
                        x=sec_df["Avg_RS%"],
                        y=sec_df["Sector"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:+.2f}% ({ldr})" for v, ldr in zip(sec_df["Avg_RS%"], sec_df["Top_Leader"])],
                        textposition="auto",
                        textfont=dict(color="#ffffff"),
                    )
                )
                style_tradingview(fig_sec, height=max(260, 36 * len(sec_df)), right_axis=False, show_crosshair=False)
                fig_sec.update_layout(
                    xaxis_title=f"Avg 20D Relative Strength vs {bench_name} (%)",
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=10, r=14, t=14, b=14),
                )
                st.plotly_chart(fig_sec, width="stretch", config={"displaylogo": False})

        ready_df = scan_df[scan_df["Status"] == "READY"]
        st.subheader(f"Exact Trade Cards ({len(ready_df)} READY)")

        if ready_df.empty:
            st.info("Abhi koi stock READY criteria pass nahi kar raha (ya Nifty 50 macro bearish hai).")
        else:
            # Batch 1 Risk Gate: build live portfolio context for evaluate_trade_gate()
            _live_paper_df = load_paper_trades()
            _live_open_df = _live_paper_df[_live_paper_df["status"] == "OPEN"] if not _live_paper_df.empty else pd.DataFrame()
            _live_closed_df = _live_paper_df[_live_paper_df["status"] == "CLOSED"] if not _live_paper_df.empty else pd.DataFrame()
            _live_prices = {t: safe_float(df["Close"].iloc[-1]) for t, df in stock_data.items() if not df.empty}
            _live_open_pos: Dict[str, dict] = {}
            _live_unreal = 0.0
            for _, _pr in _live_open_df.iterrows():
                _pt = str(_pr["ticker"])
                _pe = safe_float(_pr["entry_price"])
                _pq = float(_pr["qty"])
                _ltp = _live_prices.get(_pt, _pe)
                _live_unreal += (_ltp - _pe) * _pq
                _live_open_pos[_pt] = {
                    "entry": _pe,
                    "stop_loss": safe_float(_pr["stop_loss"]),
                    "qty": _pq,
                    "sector": str(_pr.get("sector", "")) or get_sector(_pt),
                }
            _live_realized = safe_float(_live_closed_df["realized_pnl"].sum()) if not _live_closed_df.empty else 0.0
            _live_equity = max(1.0, float(capital) + _live_realized + _live_unreal)
            _live_peak = max(float(capital), _live_equity)
            _close_mat = {t: df["Close"] for t, df in stock_data.items() if not df.empty and "Close" in df.columns}
            _live_returns_df = pd.DataFrame(_close_mat).pct_change() if _close_mat else pd.DataFrame()

            cols = st.columns(min(3, len(ready_df)))
            for idx, (_, row) in enumerate(ready_df.iterrows()):
                gate_ok, gate_qty, gate_reason = evaluate_trade_gate(
                    ticker=str(row["Ticker"]),
                    entry_price=float(row["Entry"]),
                    stop_loss=float(row["StopLoss"]),
                    equity=_live_equity,
                    peak_equity=_live_peak,
                    open_positions=_live_open_pos,
                    returns_df=_live_returns_df,
                    current_prices=_live_prices,
                    config=risk_cfg,
                    allow_fractional=allow_frac,
                )
                qty = (round(float(gate_qty), 4) if allow_frac else int(gate_qty)) if gate_ok else (round(float(row["Qty (1% Risk)"]), 4) if allow_frac else int(row["Qty (1% Risk)"]))
                with cols[idx % len(cols)]:
                    with st.container(border=True):
                        st.markdown(f"### {row['Ticker']} · {row['Score']}/100")
                        st.caption(f"{row['Sector']} · {row['Setup']}")
                        st.metric("Entry Price", f"{curr}{row['Entry']:,.2f}")
                        pos_cost = qty * float(row['Entry'])
                        max_risk_amt = qty * max(0.0, float(row['Entry']) - float(row['StopLoss']))
                        est_reward_amt = qty * max(0.0, float(row['Target']) - float(row['Entry']))
                        st.write(f"**ATR Stop-Loss:** {curr}{row['StopLoss']:,.2f} · **Target:** {curr}{row['Target']:,.2f}")
                        st.write(f"**{risk_per_trade_pct:.2f}% Risk Qty:** `{qty}` {'units' if allow_frac else 'shares'} (Cost: **{curr}{pos_cost:,.0f}**)")
                        st.caption(f"Max Risk: {curr}{max_risk_amt:,.0f} · Est. Reward: {curr}{est_reward_amt:,.0f}")
                        if gate_ok:
                            st.caption("🛡️ Risk Gate: **APPROVED** (Heat, Sector, Corr & Duplicate OK)")
                        else:
                            st.error(f"🚫 Risk Gate Blocked: {gate_reason}")

                        b1, b2, b3 = st.columns(3)
                        if b1.button("Paper Buy" if is_admin else "🔒 Paper Buy", key=f"pb_{row['Ticker']}", width="stretch", disabled=(not is_admin) or (not gate_ok)):
                            if qty > 0 and gate_ok:
                                st.session_state["_confirm_pb_ticker"] = str(row["Ticker"])
                        if st.session_state.get("_confirm_pb_ticker") == str(row["Ticker"]):
                            st.warning(f"Confirm Paper Buy **{row['Ticker']}** ({qty} qty @ {curr}{row['Entry']:,.2f})?")
                            cb1, cb2 = st.columns(2)
                            if cb1.button("✅ Yes, Buy", key=f"pb_yes_{row['Ticker']}", width="stretch"):
                                st.session_state.pop("_confirm_pb_ticker", None)
                                _ok_now, _qty_now, _rsn_now = evaluate_trade_gate(
                                    ticker=str(row["Ticker"]),
                                    entry_price=float(row["Entry"]),
                                    stop_loss=float(row["StopLoss"]),
                                    equity=_live_equity,
                                    peak_equity=_live_peak,
                                    open_positions=_live_open_pos,
                                    returns_df=_live_returns_df,
                                    current_prices=_live_prices,
                                    config=risk_cfg,
                                    allow_fractional=allow_frac,
                                )
                                if not _ok_now:
                                    st.error(f"🛡️ Risk Gate Blocked: {_rsn_now}")
                                else:
                                    final_qty = round(float(_qty_now), 4) if allow_frac else int(_qty_now)
                                    add_paper_trade(
                                        ticker=row["Ticker"],
                                        sector=row["Sector"],
                                        setup=row["Setup"],
                                        entry_price=row["Entry"],
                                        stop_loss=row["StopLoss"],
                                        target=row["Target"],
                                        qty=final_qty,
                                    )
                                    try:
                                        log_activity(
                                            "PAPER_BUY",
                                            str(row["Ticker"]),
                                            f"Qty {final_qty} @ {curr}{row['Entry']:,.2f} | SL {curr}{row['StopLoss']:,.2f} | TP {curr}{row['Target']:,.2f}",
                                            source="APP",
                                        )
                                    except Exception:
                                        pass
                                    st.toast(f"Paper trade logged for {row['Ticker']} ({final_qty} qty)!")
                                    st.rerun()
                            if cb2.button("❌ Cancel", key=f"pb_no_{row['Ticker']}", width="stretch"):
                                st.session_state.pop("_confirm_pb_ticker", None)
                                st.rerun()
                        if b2.button("Telegram", key=f"tg_{row['Ticker']}", width="stretch", disabled=not is_admin):
                            msg = format_signal_message(row.to_dict(), qty)
                            ok, info = send_telegram_alert(msg)
                            if ok:
                                try:
                                    log_activity("TELEGRAM_SENT", str(row["Ticker"]), f"Manual alert sent (Qty {qty})", source="APP")
                                except Exception:
                                    pass
                                st.success(info)
                            else:
                                st.info(info)
                                st.code(msg, language="text")
                        if b3.button("📉 Chart", key=f"ch_{row['Ticker']}", width="stretch"):
                            jump_to_chart(str(row["Ticker"]))

# ----------------------------------------------------------------------------
# TAB 2: INTERACTIVE SMART CHARTS (TRADINGVIEW PRO STYLE)
# ----------------------------------------------------------------------------
with tab2:
    c_sel, c_rng = st.columns([2, 1])
    _avail_syms = list(stock_data.keys())
    if "_pending_chart_symbol" in st.session_state:
        _pend_sym = st.session_state.pop("_pending_chart_symbol")
        if _pend_sym in _avail_syms:
            st.session_state["chart_symbol_select"] = _pend_sym
    if st.session_state.get("chart_symbol_select") not in _avail_syms and _avail_syms:
        st.session_state["chart_symbol_select"] = _avail_syms[0]
    selected_ticker = c_sel.selectbox("Select Symbol", options=_avail_syms, key="chart_symbol_select")
    range_choice = c_rng.selectbox("Range", options=["1M (22D)", "3M (65D)", "6M (130D)", "1Y (252D)"], index=3)
    bars_map = {"1M (22D)": 22, "3M (65D)": 65, "6M (130D)": 130, "1Y (252D)": 252}
    bars_to_show = bars_map[range_choice]

    # TradingView-style compact layer toggles
    tg1, tg2, tg3, tg4, tg5 = st.columns(5)
    show_ema = tg1.checkbox("EMA 20/50", value=True, key="tv_ema")
    show_fvg = tg2.checkbox("FVG Zones", value=True, key="tv_fvg")
    show_gaps = tg3.checkbox("Market Gaps", value=True, key="tv_gaps")
    show_vol = tg4.checkbox("Volume", value=True, key="tv_vol")
    show_levels = tg5.checkbox("TP / SL", value=True, key="tv_levels")

    df_full = add_indicators(stock_data[selected_ticker])
    df_chart = df_full.tail(bars_to_show)
    fvg_zones = detect_fvg_zones(df_chart, lookback=bars_to_show)
    gap_zones = detect_market_gaps(df_chart, lookback=bars_to_show)

    # TradingView-style OHLC Live Header Strip
    last_bar = df_chart.iloc[-1]
    prev_bar = df_chart.iloc[-2] if len(df_chart) >= 2 else last_bar
    ltp = safe_float(last_bar["Close"])
    prev_c = safe_float(prev_bar["Close"], default=ltp)
    chg = ltp - prev_c
    chg_pct = (chg / prev_c * 100.0) if prev_c > 0 else 0.0
    chg_color = "#26a69a" if chg >= 0 else "#ef5350"
    st.markdown(
        f"""
        <div style="background:#0B1324;border:1px solid #1E3A5F;border-radius:10px;padding:10px 14px;margin-bottom:8px;color:#d1d4dc;font-family:Inter,sans-serif;">
          <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:6px;">
            <div>
              <span style="font-size:17px;font-weight:700;color:#ffffff;">{selected_ticker}</span>
              <span style="font-size:12px;color:#787b86;margin-left:6px;">1D · {get_sector(selected_ticker)}</span>
            </div>
            <div>
              <span style="font-size:18px;font-weight:700;color:#ffffff;">{curr}{ltp:,.2f}</span>
              <span style="font-size:13px;font-weight:600;color:{chg_color};margin-left:6px;">{chg:+.2f} ({chg_pct:+.2f}%)</span>
            </div>
          </div>
          <div style="font-size:11px;color:#9598a1;margin-top:4px;">
            O: <b style="color:#d1d4dc;">{curr}{safe_float(last_bar['Open']):,.2f}</b> &nbsp;
            H: <b style="color:#26a69a;">{curr}{safe_float(last_bar['High']):,.2f}</b> &nbsp;
            L: <b style="color:#ef5350;">{curr}{safe_float(last_bar['Low']):,.2f}</b> &nbsp;
            C: <b style="color:#d1d4dc;">{curr}{ltp:,.2f}</b> &nbsp;
            RSI14: <b style="color:#f59e0b;">{safe_float(last_bar.get('RSI14', 50)):.1f}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Optional one-tap external links (in-app chart stays default & clean)
    _ext_sym = selected_ticker.upper().strip()
    if _ext_sym.endswith(".NS"):
        _tv_symbol = "NSE:" + _ext_sym[:-3].replace("&", "_").replace("-", "_")
    elif _ext_sym == "^NSEI":
        _tv_symbol = "NSE:NIFTY"
    elif _ext_sym == "^NSEBANK":
        _tv_symbol = "NSE:BANKNIFTY"
    else:
        _tv_symbol = _ext_sym
    _ext_c1, _ext_c2 = st.columns(2)
    with _ext_c1:
        st.link_button(
            f"📈 TradingView ({_tv_symbol})",
            f"https://in.tradingview.com/chart/?symbol={_tv_symbol}",
            use_container_width=True,
        )
    with _ext_c2:
        st.link_button(
            "🏦 Open Angel One",
            "https://angelone.onelink.me/",
            use_container_width=True,
        )

    chart_engine = st.radio(
        "Chart Engine",
        ["⚡ TradingView Interactive (Mobile 60fps)", "📐 Plotly SMC (FVG & Gaps)"],
        horizontal=True,
        label_visibility="collapsed",
        key="chart_engine_choice",
    )

    _tv_trade_level = None
    if show_levels:
        try:
            _p_all_tv = load_paper_trades()
            if not _p_all_tv.empty:
                _p_op_tv = _p_all_tv[
                    (_p_all_tv["ticker"] == selected_ticker)
                    & (_p_all_tv["status"].astype(str).str.upper() == "OPEN")
                ]
                if not _p_op_tv.empty:
                    _tr_tv = _p_op_tv.iloc[0]
                    _tv_trade_level = {
                        "mode": "OPEN",
                        "entry": safe_float(_tr_tv["entry_price"]),
                        "sl": safe_float(_tr_tv["stop_loss"]),
                        "tp": safe_float(_tr_tv["target"]),
                        "qty": safe_float(_tr_tv["qty"]),
                    }
        except Exception:
            _tv_trade_level = None
        if _tv_trade_level is None and not scan_df.empty:
            _sm_tv = scan_df[(scan_df["Ticker"] == selected_ticker) & (scan_df["Status"] == "READY")]
            if not _sm_tv.empty:
                _sr_tv = _sm_tv.iloc[0]
                _tv_trade_level = {
                    "mode": "READY",
                    "entry": safe_float(_sr_tv["Entry"]),
                    "sl": safe_float(_sr_tv["StopLoss"]),
                    "tp": safe_float(_sr_tv["Target"]),
                    "qty": safe_float(_sr_tv.get("Qty (1% Risk)", 0)),
                }

    if "TradingView" in chart_engine:
        render_tradingview_lightweight_chart(
            df_chart=df_chart,
            show_ema=show_ema,
            show_vol=show_vol,
            trade_level=_tv_trade_level,
            height=430,
        )
        if _tv_trade_level and _tv_trade_level["entry"] > 0:
            if _tv_trade_level["mode"] == "OPEN":
                _live_pnl_tv = (ltp - _tv_trade_level["entry"]) * _tv_trade_level["qty"]
                st.caption(
                    f"📌 **Active Paper Position:** Qty `{_tv_trade_level['qty']}` · "
                    f"Entry `{curr}{_tv_trade_level['entry']:,.2f}` · "
                    f"SL `{curr}{_tv_trade_level['sl']:,.2f}` · "
                    f"TP `{curr}{_tv_trade_level['tp']:,.2f}` · "
                    f"Live P&L: **{curr}{_live_pnl_tv:+,.2f}**"
                )
            else:
                st.caption(
                    f"🎯 **READY Signal Levels:** Plan Entry `{curr}{_tv_trade_level['entry']:,.2f}` · "
                    f"SL `{curr}{_tv_trade_level['sl']:,.2f}` · "
                    f"TP `{curr}{_tv_trade_level['tp']:,.2f}`"
                )
        st.caption("Pinch-to-zoom aur swipe pan 60fps par active hai. FVG/Gap boxes dekhne ke liye **Plotly SMC** par switch karein.")

    if show_vol:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.78, 0.22])
    else:
        fig = make_subplots(rows=1, cols=1)

    fig.add_trace(
        go.Candlestick(
            x=df_chart.index,
            open=df_chart["Open"],
            high=df_chart["High"],
            low=df_chart["Low"],
            close=df_chart["Close"],
            name=selected_ticker,
            increasing=dict(line=dict(color="#26a69a", width=1), fillcolor="#26a69a"),
            decreasing=dict(line=dict(color="#ef5350", width=1), fillcolor="#ef5350"),
        ),
        row=1,
        col=1,
    )

    if show_ema:
        fig.add_trace(
            go.Scatter(
                x=df_chart.index,
                y=df_chart["EMA20"],
                mode="lines",
                name="EMA20",
                line=dict(color="#2962ff", width=1.8),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df_chart.index,
                y=df_chart["EMA50"],
                mode="lines",
                name="EMA50",
                line=dict(color="#ff9800", width=1.4, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if show_vol:
        vol_colors = [
            "rgba(38,166,154,0.55)" if c >= o else "rgba(239,83,80,0.55)"
            for o, c in zip(df_chart["Open"], df_chart["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=df_chart.index,
                y=df_chart["Volume"],
                name="Volume",
                marker_color=vol_colors,
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    last_dt = df_chart.index[-1]

    # Plot Bullish/Bearish FVG Boxes + 50% Midpoint Line (only 3 most recent fresh zones)
    if show_fvg:
        fresh_fvgs = [z for z in fvg_zones if z.get("is_fresh", True)][-3:]
        for z in fresh_fvgs:
            is_bull = z["type"] == "Bullish FVG"
            fill_col = "rgba(38, 166, 154, 0.16)" if is_bull else "rgba(239, 83, 80, 0.16)"
            line_col = "rgba(38, 166, 154, 0.65)" if is_bull else "rgba(239, 83, 80, 0.65)"
            fig.add_shape(
                type="rect",
                x0=z["start_date"],
                x1=last_dt,
                y0=z["bottom"],
                y1=z["top"],
                fillcolor=fill_col,
                line=dict(color=line_col, width=1),
                row=1,
                col=1,
            )
            fig.add_shape(
                type="line",
                x0=z["start_date"],
                x1=last_dt,
                y0=z["midpoint"],
                y1=z["midpoint"],
                line=dict(color=line_col, width=1, dash="dash"),
                row=1,
                col=1,
            )

    # Plot Market Gap Zones (only 2 most recent unfilled gaps)
    if show_gaps:
        unfilled_gaps = [g for g in gap_zones if not g.get("filled", False)][-2:]
        for g in unfilled_gaps:
            g_col = "rgba(41, 98, 255, 0.20)" if g["direction"] == "Gap Up" else "rgba(255, 152, 0, 0.20)"
            fig.add_shape(
                type="rect",
                x0=g["prev_date"],
                x1=g["date"],
                y0=g["bottom"],
                y1=g["top"],
                fillcolor=g_col,
                line=dict(color="rgba(41, 98, 255, 0.75)", width=1),
                row=1,
                col=1,
            )

    # TradingView Horizontal Last-Price Dotted Line + Right-Axis Badge
    fig.add_hline(
        y=ltp,
        line_dash="dot",
        line_color=chg_color,
        line_width=1.2,
        annotation_text=f" {curr}{ltp:,.2f} ",
        annotation_position="right",
        annotation_bgcolor=chg_color,
        annotation_font_color="#ffffff",
        annotation_font_size=11,
        row=1,
        col=1,
    )

    # Active Paper Trade (or READY Signal) Entry / SL / TP Lines
    if show_levels:
        _chart_trade_level = None
        try:
            _p_all = load_paper_trades()
            if not _p_all.empty:
                _p_open = _p_all[
                    (_p_all["ticker"] == selected_ticker)
                    & (_p_all["status"].astype(str).str.upper() == "OPEN")
                ]
                if not _p_open.empty:
                    _tr = _p_open.iloc[0]
                    _chart_trade_level = {
                        "mode": "OPEN",
                        "entry": safe_float(_tr["entry_price"]),
                        "sl": safe_float(_tr["stop_loss"]),
                        "tp": safe_float(_tr["target"]),
                        "qty": safe_float(_tr["qty"]),
                    }
        except Exception:
            _chart_trade_level = None

        if _chart_trade_level is None and not scan_df.empty:
            _s_match = scan_df[(scan_df["Ticker"] == selected_ticker) & (scan_df["Status"] == "READY")]
            if not _s_match.empty:
                _sr = _s_match.iloc[0]
                _chart_trade_level = {
                    "mode": "READY",
                    "entry": safe_float(_sr["Entry"]),
                    "sl": safe_float(_sr["StopLoss"]),
                    "tp": safe_float(_sr["Target"]),
                    "qty": safe_float(_sr.get("Qty (1% Risk)", 0)),
                }

        if _chart_trade_level is not None and _chart_trade_level["entry"] > 0:
            _is_open = _chart_trade_level["mode"] == "OPEN"
            _e_lbl = "Entry" if _is_open else "Plan Entry"
            _sl_lbl = "SL" if _is_open else "Plan SL"
            _tp_lbl = "TP" if _is_open else "Plan TP"

            if _chart_trade_level["tp"] > 0:
                fig.add_hline(
                    y=_chart_trade_level["tp"],
                    line_dash="dash",
                    line_color="#26a69a",
                    line_width=1.6,
                    annotation_text=f" {_tp_lbl} {curr}{_chart_trade_level['tp']:,.2f} ",
                    annotation_position="top left",
                    annotation_bgcolor="rgba(38, 166, 154, 0.90)",
                    annotation_font_color="#ffffff",
                    annotation_font_size=10,
                    row=1,
                    col=1,
                )
            fig.add_hline(
                y=_chart_trade_level["entry"],
                line_dash="solid" if _is_open else "dot",
                line_color="#2962ff",
                line_width=1.6,
                annotation_text=f" {_e_lbl} {curr}{_chart_trade_level['entry']:,.2f} ",
                annotation_position="top left",
                annotation_bgcolor="rgba(41, 98, 255, 0.90)",
                annotation_font_color="#ffffff",
                annotation_font_size=10,
                row=1,
                col=1,
            )
            if _chart_trade_level["sl"] > 0:
                fig.add_hline(
                    y=_chart_trade_level["sl"],
                    line_dash="dash",
                    line_color="#ef5350",
                    line_width=1.6,
                    annotation_text=f" {_sl_lbl} {curr}{_chart_trade_level['sl']:,.2f} ",
                    annotation_position="bottom left",
                    annotation_bgcolor="rgba(239, 83, 80, 0.90)",
                    annotation_font_color="#ffffff",
                    annotation_font_size=10,
                    row=1,
                    col=1,
                )
            if _is_open:
                _live_pnl = (ltp - _chart_trade_level["entry"]) * _chart_trade_level["qty"]
                st.caption(
                    f"📌 **Active Paper Position:** Qty `{_chart_trade_level['qty']}` · "
                    f"Entry `{curr}{_chart_trade_level['entry']:,.2f}` · "
                    f"SL `{curr}{_chart_trade_level['sl']:,.2f}` · "
                    f"TP `{curr}{_chart_trade_level['tp']:,.2f}` · "
                    f"Live P&L: **{curr}{_live_pnl:+,.2f}**"
                )
            else:
                st.caption(
                    f"🎯 **READY Signal Levels:** Plan Entry `{curr}{_chart_trade_level['entry']:,.2f}` · "
                    f"SL `{curr}{_chart_trade_level['sl']:,.2f}` · "
                    f"TP `{curr}{_chart_trade_level['tp']:,.2f}`"
                )

    # Overlay Backtest Buy / Sell Markers
    if "trade_log" in bt_results and not bt_results["trade_log"].empty:
        tlog = bt_results["trade_log"]
        sub_t = tlog[tlog["Ticker"] == selected_ticker]
        if not sub_t.empty:
            start_dt = df_chart.index[0]
            buy_x, buy_y, sell_x, sell_y = [], [], [], []
            for _, tr in sub_t.iterrows():
                ed = pd.Timestamp(tr["EntryDate"])
                xd = pd.Timestamp(tr["ExitDate"])
                if ed >= start_dt:
                    buy_x.append(ed)
                    buy_y.append(tr["Entry"])
                if xd >= start_dt:
                    sell_x.append(xd)
                    sell_y.append(tr["Exit"])
            if buy_x:
                fig.add_trace(
                    go.Scatter(
                        x=buy_x,
                        y=buy_y,
                        mode="markers",
                        name="Buy",
                        marker=dict(symbol="triangle-up", size=12, color="#26a69a", line=dict(color="#ffffff", width=1)),
                    ),
                    row=1,
                    col=1,
                )
            if sell_x:
                fig.add_trace(
                    go.Scatter(
                        x=sell_x,
                        y=sell_y,
                        mode="markers",
                        name="Sell",
                        marker=dict(symbol="triangle-down", size=12, color="#ef5350", line=dict(color="#ffffff", width=1)),
                    ),
                    row=1,
                    col=1,
                )

    # Auto-pad Y-axis so TP & SL lines are never cut off at top/bottom
    _y_lows = [float(df_chart["Low"].min())]
    _y_highs = [float(df_chart["High"].max())]
    if show_levels and "_chart_trade_level" in locals() and _chart_trade_level is not None:
        if _chart_trade_level.get("sl", 0) > 0:
            _y_lows.append(float(_chart_trade_level["sl"]))
        if _chart_trade_level.get("tp", 0) > 0:
            _y_highs.append(float(_chart_trade_level["tp"]))
    _ymin, _ymax = min(_y_lows), max(_y_highs)
    _ypad = max((_ymax - _ymin) * 0.08, _ymax * 0.01)

    fig.update_layout(
        height=520,
        template="plotly_dark",
        paper_bgcolor="#0B1324",
        plot_bgcolor="#0B1324",
        font=dict(color="#d1d4dc", family="Inter, sans-serif", size=11),
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=68, t=18, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        dragmode="pan",
    )
    fig.update_yaxes(range=[_ymin - _ypad, _ymax + _ypad], row=1, col=1)
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_xaxes(
        gridcolor="#162440",
        showline=True,
        linecolor="#1E3A5F",
        showspikes=True,
        spikemode="across",
        spikecolor="#787b86",
        spikethickness=1,
        spikedash="dash",
    )
    fig.update_yaxes(
        side="right",
        gridcolor="#162440",
        showline=True,
        linecolor="#1E3A5F",
        showspikes=True,
        spikemode="across",
        spikecolor="#787b86",
        spikethickness=1,
        spikedash="dash",
        row=1,
        col=1,
    )
    if show_vol:
        fig.update_yaxes(side="right", gridcolor="#162440", showticklabels=False, row=2, col=1)

    if "Plotly" in chart_engine:
        st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})

    c_fvg, c_gap = st.columns(2)
    with c_fvg:
        st.caption(f"Detected FVG Zones ({len(fvg_zones)}) — 50% midpoint shown as dashed line")
        if fvg_zones:
            st.dataframe(
                pd.DataFrame(fvg_zones[-6:])[["type", "bottom", "midpoint", "top", "mitigated_50", "is_fresh"]],
                width="stretch",
                hide_index=True,
            )
    with c_gap:
        st.caption(f"Detected Market Gaps ({len(gap_zones)})")
        if gap_zones:
            st.dataframe(
                pd.DataFrame(gap_zones[-6:])[["direction", "gap_class", "gap_pct", "vol_ratio", "filled"]],
                width="stretch",
                hide_index=True,
            )

    # Company Health Badge (Fundamental Check)
    with st.expander(f"Company Health Badge — {selected_ticker}", expanded=True):
        if use_demo_mode:
            st.caption("Turn off Offline Demo Data Mode to view live company financial ratios.")
        else:
            ch = get_company_health(selected_ticker)
            if ch.get("applicable"):
                hc1, hc2, hc3, hc4 = st.columns(4)
                hc1.metric("Health Verdict", ch["badge"], f"Score {ch['score']}/100")
                hc2.metric("P/E Ratio", f"{ch['pe']}" if ch.get("pe") else "N/A")
                hc3.metric("ROE %", f"{ch['roe']}%" if ch.get("roe") is not None else "N/A")
                hc4.metric("Debt / Equity", f"{ch['dte']}%" if ch.get("dte") is not None else "N/A")
                if ch.get("strengths"):
                    st.caption("Strengths: " + " · ".join(ch["strengths"]))
                if ch.get("flags"):
                    st.warning("Watchouts: " + " · ".join(ch["flags"]))
            else:
                st.caption(f"**{ch['badge']}** — {ch.get('note', '')}")

    # Upgrade #4: News & Earnings Risk Shield
    with st.expander(f"News & Earnings Risk Shield — {selected_ticker}", expanded=False):
        if use_demo_mode:
            st.caption("Turn off Offline Demo Data Mode to load live headlines & earnings dates.")
        else:
            ns = get_news_shield(selected_ticker)
            last_ed = ns.get("last_earnings_date") or "N/A"
            next_ed = ns.get("next_earnings_date") or "TBA"
            if ns.get("earnings_warning"):
                st.warning(f"Upcoming Earnings Alert — **Next:** {next_ed} | **Last:** {last_ed} (watch for gap risk!)")
            else:
                st.info(f"**Last Earnings:** {last_ed} &nbsp;·&nbsp; **Next Earnings:** {next_ed}")
            if ns["caution_count"] > 0:
                st.warning(f"{ns['caution_count']} headline(s) flagged with CAUTION keywords — check before entering.")
            if ns["headlines"]:
                for h in ns["headlines"]:
                    badge = "🔴" if h["tag"] == "CAUTION" else ("🟢" if h["tag"] == "POSITIVE" else "⚪")
                    if h["link"]:
                        st.markdown(f"{badge} **[{h['title']}]({h['link']})** — _{h['publisher']}_")
                    else:
                        st.markdown(f"{badge} **{h['title']}** — _{h['publisher']}_")
            else:
                st.caption("No recent headlines returned for this ticker right now.")

# ----------------------------------------------------------------------------
# TAB 3: PORTFOLIO BACKTEST & ANALYTICS
# ----------------------------------------------------------------------------
with tab3:
    if "error" in bt_results:
        st.error(bt_results["error"])
    else:
        m = bt_results["metrics"]
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Final Equity", f"{curr}{m['FinalEquity']:,.0f}", f"{m['NetReturn%']}% ({m.get('CAGR%', 0)}%/yr)")
        k2.metric("Max Drawdown", f"{m['MaxDrawdown%']}%")
        k3.metric("Win Rate", f"{m['WinRate%']}%")
        k4.metric("Profit Factor", f"{m['ProfitFactor']}", f"Payoff {m.get('PayoffRatio', 0)}x")
        k5.metric("CAPM Alpha", f"{m['Alpha%']}%")
        k6.metric("Beta", f"{m['Beta']}")

        eq_df = bt_results["equity_curve"]
        fig_eq = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.70, 0.30])
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df.index,
                y=eq_df["Equity"],
                name=f"Maddy AI ({curr})",
                line=dict(color="#26a69a", width=2.4),
                fill="tozeroy",
                fillcolor="rgba(38, 166, 154, 0.08)",
            ),
            row=1,
            col=1,
        )
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df.index,
                y=eq_df["NiftyNorm"],
                name=f"{bench_name} ({curr})",
                line=dict(color="#787b86", width=1.6, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig_eq.add_trace(
            go.Scatter(
                x=eq_df.index,
                y=eq_df["Drawdown%"],
                name="Drawdown %",
                fill="tozeroy",
                fillcolor="rgba(239, 83, 80, 0.22)",
                line=dict(color="#ef5350", width=1.5),
            ),
            row=2,
            col=1,
        )
        style_tradingview(fig_eq, height=520, right_axis=True, show_crosshair=True)
        fig_eq.update_layout(dragmode="pan")
        st.plotly_chart(fig_eq, width="stretch", config={"scrollZoom": True, "displaylogo": False})

        if "yearly_breakdown" in bt_results and not bt_results["yearly_breakdown"].empty:
            st.subheader("Yearly Performance Breakdown (Maddy AI vs Benchmark)")
            st.dataframe(bt_results["yearly_breakdown"], width="stretch", hide_index=True)

        c_tl, c_rj = st.columns(2)
        with c_tl:
            st.subheader(f"Complete Trade Log ({m['TotalTrades']})")
            if not bt_results["trade_log"].empty:
                st.dataframe(bt_results["trade_log"], width="stretch", hide_index=True)
            else:
                st.info("No closed trades in this window.")
        with c_rj:
            st.subheader(f"Rejection Ledger ({m['Rejections']})")
            if not bt_results["rejection_ledger"].empty:
                st.dataframe(bt_results["rejection_ledger"], width="stretch", hide_index=True)
            else:
                st.info("No signals were rejected by the Institutional Risk Gate.")

# ----------------------------------------------------------------------------
# TAB 4: STRESS TESTING LAB (QUANT VALIDATION)
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("1. Block-Bootstrap Monte Carlo (1,000 Simulations)")
    if "equity_curve" in bt_results:
        mc = run_block_bootstrap_mc(
            bt_results["equity_curve"]["Equity"],
            initial_capital=float(capital),
            n_sims=1000,
            block_size=5,
            ruin_dd_pct=risk_cfg.kill_switch_dd_pct,
        )
        if "error" in mc:
            st.warning(mc["error"])
        else:
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Risk of Ruin (25% DD)", f"{mc['risk_of_ruin_pct']}%")
            mc2.metric("Median Max Drawdown", f"{mc['median_max_dd_pct']}%")
            mc3.metric("5th %ile Worst Equity", f"{curr}{mc['p5_final_equity']:,.0f}")
            mc4.metric("Median Final Equity", f"{curr}{mc['median_final_equity']:,.0f}")

            x_days = list(range(1, mc["n_days"] + 1))
            fig_mc = go.Figure()
            for path in mc["sample_paths"]:
                fig_mc.add_trace(
                    go.Scatter(x=x_days, y=path, mode="lines", line=dict(color="rgba(148,163,184,0.22)", width=1), showlegend=False)
                )
            fig_mc.add_trace(go.Scatter(x=x_days, y=mc["p95_path"], name="95th %ile", line=dict(color="#26a69a", width=2)))
            fig_mc.add_trace(go.Scatter(x=x_days, y=mc["p50_path"], name="Median (50th)", line=dict(color="#2962ff", width=2.5)))
            fig_mc.add_trace(go.Scatter(x=x_days, y=mc["p5_path"], name="5th %ile Worst-Case", line=dict(color="#ef5350", width=2)))
            style_tradingview(fig_mc, height=400, right_axis=True, show_crosshair=True)
            fig_mc.update_layout(xaxis_title="Trading Days", yaxis_title=f"Equity ({curr})")
            st.plotly_chart(fig_mc, width="stretch", config={"displaylogo": False})

    st.divider()
    st.subheader("2. Parameter Stability Heatmap & Walk-Forward Optimization (WFO)")
    if st.button("Run Heatmap + Walk-Forward Validation", type="primary"):
        with st.spinner("Running SL x TP stability grid & WFO splits..."):
            hm_df = run_parameter_heatmap(stock_data, nifty_df, initial_capital=float(capital), strategy_mode=strategy_mode, max_atr_pct=max_atr_pct, allow_fractional=allow_frac)
            wfo_df = run_walk_forward_validation(stock_data, nifty_df, initial_capital=float(capital), strategy_mode=strategy_mode, n_splits=3, max_atr_pct=max_atr_pct, allow_fractional=allow_frac)

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=hm_df.values,
                x=list(hm_df.columns),
                y=list(hm_df.index),
                colorscale="RdYlGn",
                text=hm_df.values,
                texttemplate="%{text}%",
            )
        )
        style_tradingview(fig_hm, height=360, right_axis=False, show_crosshair=False)
        _hm_title = "Net Return % (Top-N vs Emergency Stop)" if "Momentum Rotation" in str(strategy_mode) else "Net Return % (SL vs TP ATR Multipliers)"
        fig_hm.update_layout(title=_hm_title)
        st.plotly_chart(fig_hm, width="stretch", config={"displaylogo": False})

        st.markdown("**Walk-Forward Optimization (In-Sample → Unseen Out-of-Sample)**")
        if not wfo_df.empty:
            st.dataframe(wfo_df, width="stretch", hide_index=True)
        else:
            st.info("Select a 2y or 3y historical window for multi-fold Walk-Forward Validation.")
    else:
        st.caption("Tap the button above to compute the SL × TP Stability Heatmap and Walk-Forward Optimization folds (kept on-demand so mobile load stays fast).")

# ----------------------------------------------------------------------------
# TAB 5: LIVE PAPER TRADING & RISK MONITOR
# ----------------------------------------------------------------------------
with tab5:
    paper_df = load_paper_trades()
    if not paper_df.empty and not use_demo_mode and is_admin:
        updated_paper_df, gtt_events = check_and_apply_gtt_exits(paper_df, stock_data)
        if gtt_events:
            restore_paper_trades_from_df(updated_paper_df)
            if is_cloud_sync_configured():
                try:
                    push_journal_to_github(
                        load_paper_trades(),
                        commit_msg=f"Auto-GTT close ({len(gtt_events)} trade(s))",
                    )
                except Exception:
                    pass
            paper_df = load_paper_trades()
            for ev in gtt_events:
                try:
                    log_activity(
                        ev["reason"].replace(" ", "_"),
                        str(ev["ticker"]),
                        f"Exit @ {curr}{ev['exit_price']:,.2f} | Net P&L: {curr}{ev['realized_pnl']:+,.2f} ({ev.get('net_pnl_pct', 0.0):+.2f}%)",
                        source="AUTO_GTT",
                    )
                except Exception:
                    pass
                pct_s = f"{ev.get('net_pnl_pct', 0.0):+.2f}%"
                res_s = ev.get("result", "")
                if "TARGET" in ev["reason"]:
                    st.success(f"🎯 {ev['reason']} ({res_s}): **{ev['ticker']}** auto-closed @ {curr}{ev['exit_price']:,.2f} | Net P&L (after exact taxes & DP): {curr}{ev['realized_pnl']:+,.2f} ({pct_s})")
                else:
                    st.warning(f"🛑 {ev['reason']} ({res_s}): **{ev['ticker']}** auto-closed @ {curr}{ev['exit_price']:,.2f} | Net P&L (after exact taxes & DP): {curr}{ev['realized_pnl']:+,.2f} ({pct_s})")
    open_df = paper_df[paper_df["status"] == "OPEN"] if not paper_df.empty else pd.DataFrame()
    closed_df = paper_df[paper_df["status"] == "CLOSED"] if not paper_df.empty else pd.DataFrame()

    latest_prices: Dict[str, float] = {
        t: safe_float(df["Close"].iloc[-1]) for t, df in stock_data.items() if not df.empty
    }

    realized_pnl = safe_float(closed_df["realized_pnl"].sum()) if not closed_df.empty else 0.0
    unrealized_pnl = 0.0
    invested_cost = 0.0
    open_pos_dict: Dict[str, dict] = {}

    if not open_df.empty:
        for _, r in open_df.iterrows():
            ltp = latest_prices.get(r["ticker"], float(r["entry_price"]))
            invested_cost += float(r["entry_price"]) * float(r["qty"])
            unrealized_pnl += (ltp - float(r["entry_price"])) * float(r["qty"])
            open_pos_dict[r["ticker"]] = {
                "entry": float(r["entry_price"]),
                "stop_loss": float(r["stop_loss"]),
                "qty": float(r["qty"]),
                "sector": r["sector"],
            }

    virtual_equity = float(capital) + realized_pnl + unrealized_pnl
    peak_virtual = max(float(capital), virtual_equity)
    dd_pct = ((peak_virtual - virtual_equity) / peak_virtual * 100.0) if peak_virtual > 0 else 0.0
    kill_switch_hit = dd_pct >= (risk_cfg.kill_switch_dd_pct * 100.0)

    port_heat_pct = compute_portfolio_heat(open_pos_dict, virtual_equity) * 100.0
    sector_exp = compute_sector_exposure(open_pos_dict, virtual_equity, latest_prices)

    free_cash = float(capital) + realized_pnl - invested_cost
    holdings_val = invested_cost + unrealized_pnl
    cash_pct = (free_cash / virtual_equity * 100.0) if virtual_equity > 0 else 0.0

    def _fmt_signed_curr(val: float) -> str:
        return f"+{curr}{val:,.2f}" if val >= 0 else f"-{curr}{abs(val):,.2f}"

    total_net_pnl = realized_pnl + unrealized_pnl
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Total Equity (Stocks + Cash)", f"{curr}{virtual_equity:,.2f}", _fmt_signed_curr(total_net_pnl))
    p2.metric("Open Trades P&L", _fmt_signed_curr(unrealized_pnl), f"{len(open_df)} Open")
    p3.metric("Closed Trades P&L", _fmt_signed_curr(realized_pnl), f"{len(closed_df)} Closed")
    _heat_status = "HALTED" if kill_switch_hit else ("HIGH (>5%)" if port_heat_pct > 5.0 else "SAFE")
    p4.metric("Portfolio Heat (Max 5%)", f"{port_heat_pct:.2f}%", _heat_status)

    c_inv, c_cash = st.columns(2)
    c_inv.metric("Invested in Stocks (Current Value)", f"{curr}{holdings_val:,.2f}", f"Cost: {curr}{invested_cost:,.2f}")
    c_cash.metric("Free Cash Available", f"{curr}{free_cash:,.2f}", f"{cash_pct:.1f}% liquid")

    # Pro Bank Transfer Milestone Card (+10% Net Profit -> 30% Bank / 70% Compound)
    _milestone_target = float(capital) * 1.10
    _net_gain_total = realized_pnl + unrealized_pnl
    _ms_needed = float(capital) * 0.10
    _ms_prog = max(0.0, min(1.0, _net_gain_total / _ms_needed)) if _ms_needed > 0 else 0.0
    _ms_ready = realized_pnl >= _ms_needed
    _bank_skim = max(0.0, realized_pnl * 0.30) if _ms_ready else (_ms_needed * 0.30)
    _compound_keep = max(0.0, realized_pnl * 0.70) if _ms_ready else (_ms_needed * 0.70)
    _ms_border = "#16a34a" if _ms_ready else "#2962ff"
    _ms_badge = "✅ READY TO TRANSFER" if _ms_ready else f"NEXT MILESTONE: {curr}{_milestone_target:,.0f}"
    st.markdown(
        f"""
        <div style="background:#0B1324;border:1px solid #1E3A5F;border-left:4px solid {_ms_border};border-radius:10px;padding:12px 14px;margin:8px 0 12px 0;color:#d1d4dc;font-family:Inter,sans-serif;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
            <span style="font-size:13px;font-weight:700;color:#ffffff;">🏦 BANK TRANSFER RULE (+10% Milestone · 70/30 Split)</span>
            <span style="font-size:11px;font-weight:700;padding:2px 9px;border-radius:999px;background:{_ms_border}22;color:{_ms_border};border:1px solid {_ms_border}66;">{_ms_badge}</span>
          </div>
          <div style="font-size:12px;color:#9598a1;margin-top:6px;">
            Progress: <b style="color:#ffffff;">{_ms_prog*100:.1f}%</b> · Realized Net: <b style="color:{'#26a69a' if realized_pnl >= 0 else '#ef5350'};">{curr}{realized_pnl:+,.2f}</b> &nbsp;|&nbsp;
            On Milestone → <b style="color:#26a69a;">30% Bank ({curr}{_bank_skim:,.0f})</b> · <b style="color:#60a5fa;">70% Compound ({curr}{_compound_keep:,.0f})</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Live Risk Gauges
    g1, g2 = st.columns(2)
    with g1:
        fig_heat = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(port_heat_pct, 2),
                number={"suffix": "%"},
                title={"text": "Portfolio Heat (Cap: 5%)"},
                gauge={
                    "axis": {"range": [0, 8]},
                    "bar": {"color": "#ef4444" if port_heat_pct > 5 else "#10b981"},
                    "threshold": {"line": {"color": "red", "width": 3}, "thickness": 0.75, "value": 5},
                },
            )
        )
        fig_heat.update_layout(
            height=260,
            template="plotly_dark",
            paper_bgcolor="#0B1324",
            plot_bgcolor="#0B1324",
            font=dict(color="#d1d4dc", family="Inter, sans-serif"),
            margin=dict(l=20, r=20, t=44, b=10),
        )
        st.plotly_chart(fig_heat, width="stretch", config={"displaylogo": False})

    with g2:
        st.markdown("**Sector Exposure (Max 30% per Sector)**")
        if sector_exp:
            for sec, frac in sorted(sector_exp.items(), key=lambda x: x[1], reverse=True):
                pct = frac * 100.0
                st.write(f"**{sec}:** {pct:.1f}% / 30%")
                st.progress(min(1.0, pct / 30.0))
        else:
            st.info("No open paper positions yet. Click **Paper Buy** in Tab 1 or log a trade below.")

    # Batch 3: Live Paper Equity Curve (mark-to-market daily portfolio curve)
    if not paper_df.empty and not nifty_df.empty:
        try:
            _eq_dates = nifty_df.index[-45:]
            _eq_vals = []
            for _d in _eq_dates:
                _d_norm = pd.Timestamp(_d).tz_localize(None).normalize() if getattr(pd.Timestamp(_d), "tz", None) else pd.Timestamp(_d).normalize()
                _real_d = 0.0
                _unreal_d = 0.0
                for _, _tr in paper_df.iterrows():
                    try:
                        _ed = pd.Timestamp(str(_tr["entry_date"])).normalize()
                    except Exception:
                        continue
                    if _d_norm < _ed:
                        continue
                    _st = str(_tr.get("status", "")).upper()
                    _xd = None
                    if _st == "CLOSED" and pd.notna(_tr.get("exit_date")) and str(_tr.get("exit_date")).strip():
                        try:
                            _xd = pd.Timestamp(str(_tr["exit_date"])).normalize()
                        except Exception:
                            _xd = None
                    if _xd is not None and _d_norm >= _xd:
                        _real_d += safe_float(_tr.get("realized_pnl", 0.0))
                    else:
                        _tk = str(_tr["ticker"])
                        _ep = safe_float(_tr["entry_price"])
                        _qt = float(_tr["qty"])
                        _px_d = _ep
                        if _tk in stock_data and not stock_data[_tk].empty:
                            _s_df = stock_data[_tk]
                            _s_idx = pd.to_datetime(_s_df.index)
                            if getattr(_s_idx, "tz", None) is not None:
                                _s_idx = _s_idx.tz_localize(None)
                            _mask = _s_idx <= _d_norm
                            if _mask.any():
                                _px_d = safe_float(_s_df["Close"].iloc[_mask.nonzero()[0][-1]], default=_ep)
                        _unreal_d += (_px_d - _ep) * _qt
                _eq_vals.append({"Date": _d_norm, "Equity": round(float(capital) + _real_d + _unreal_d, 2)})
            if _eq_vals:
                _eq_live_df = pd.DataFrame(_eq_vals)
                _eq_col = "#10B981" if _eq_live_df["Equity"].iloc[-1] >= float(capital) else "#3B82F6"
                _eq_min = float(_eq_live_df["Equity"].min())
                _eq_max = float(_eq_live_df["Equity"].max())
                _eq_span = max(_eq_max - _eq_min, float(capital) * 0.015)
                _y_lo = _eq_min - (_eq_span * 0.25)
                _y_hi = _eq_max + (_eq_span * 0.25)
                _fig_peq = go.Figure(
                    go.Scatter(
                        x=_eq_live_df["Date"],
                        y=_eq_live_df["Equity"],
                        mode="lines",
                        line=dict(color=_eq_col, width=2.4),
                        name="Live Paper Equity",
                    )
                )
                _fig_peq.add_hline(y=float(capital), line_dash="dot", line_color="#64748B", line_width=1)
                style_tradingview(_fig_peq, height=230, right_axis=True, show_crosshair=True)
                _fig_peq.update_layout(
                    title="Live Paper Equity Curve (Last 45 Trading Days)",
                    yaxis=dict(range=[_y_lo, _y_hi]),
                    margin=dict(l=8, r=14, t=34, b=10),
                )
                st.plotly_chart(_fig_peq, width="stretch", config={"displaylogo": False})
        except Exception:
            pass

    # Sector Weak lookup for Open Position badges
    _weak_sectors_set = set()
    try:
        _sec_radar_df = compute_sector_strength(scan_df) if not scan_df.empty else pd.DataFrame()
        if not _sec_radar_df.empty:
            _weak_sectors_set = set(_sec_radar_df[_sec_radar_df["Avg_RS%"] <= 0.0]["Sector"].tolist())
    except Exception:
        _weak_sectors_set = set()

    # Open Positions Management
    _tv_raw_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 28" fill="none">'
        '<path d="M14 22H7V11H0V4h14v18zM28 22h-8l7.5-18h8L28 22z" fill="#FFFFFF"/>'
        '<circle cx="20" cy="8" r="4" fill="#FFFFFF"/></svg>'
    )
    _tv_logo_uri = "data:image/svg+xml;base64," + base64.b64encode(_tv_raw_svg.encode("utf-8")).decode("ascii")
    _tv_logo_img = (
        f'<img src="{_tv_logo_uri}" alt="TV" width="15" height="12" '
        'style="display:inline-block;vertical-align:middle;margin-right:6px;flex-shrink:0;"/>'
    )

    def _render_trade_details_content(
        tr: Dict[str, Any],
        cur_ltp: float,
        currency_sym: str,
        eq_val: float,
        tv_symbol: str,
    ) -> None:
        _sym = str(tr.get("ticker", ""))
        _sec = str(tr.get("sector", "General"))
        _setup_raw = str(tr.get("setup", "") or "")
        _is_m = "momentum" in _setup_raw.lower()
        _strat_label = "🟣 Momentum · Top-5 Rotation" if _is_m else "🔵 Balanced"
        _entry = float(tr.get("entry_price", 0.0) or 0.0)
        _qty = float(tr.get("qty", 0.0) or 0.0)
        _sl = float(tr.get("stop_loss", 0.0) or 0.0)
        _tp = float(tr.get("target", 0.0) or 0.0)
        _invested = _entry * _qty
        _cur_val = cur_ltp * _qty
        _bill = compute_indian_delivery_bill(_entry, cur_ltp, _qty, is_nse=_sym.endswith(".NS"))
        _gross_pnl = float(_bill["gross_pnl"])
        _tot_chg = float(_bill["total_charges"])
        _net_pnl = float(_bill["net_in_hand"])
        _net_pct = float(_bill["net_pct"])
        _gross_pct = ((cur_ltp - _entry) / _entry * 100.0) if _entry > 0 else 0.0
        _sl_dist_pct = ((cur_ltp - _sl) / cur_ltp * 100.0) if cur_ltp > 0 else 0.0
        _tp_away_pct = ((_tp - cur_ltp) / cur_ltp * 100.0) if cur_ltp > 0 else 0.0
        _risk_per_share = max(0.0, _entry - _sl)
        _risk_rs = _risk_per_share * _qty
        _risk_eq_pct = (_risk_rs / eq_val * 100.0) if eq_val > 0 else 0.0
        _r_mult_str = f"{((cur_ltp - _entry) / _risk_per_share):+.2f}R" if _risk_per_share > 0 else "N/A"
        _entry_dt_raw = str(tr.get("entry_date", "") or "")
        _entry_fmt = _entry_dt_raw
        _hold_str = "—"
        try:
            _ts = pd.Timestamp(_entry_dt_raw)
            if _ts.tzinfo is None:
                _ts_ist = _ts.tz_localize(IST)
            else:
                _ts_ist = _ts.tz_convert(IST)
            _now_ist = pd.Timestamp.now(tz=IST)
            _hold_days = max(0, (_now_ist.normalize() - _ts_ist.normalize()).days)
            _has_time = not (_ts_ist.hour == 0 and _ts_ist.minute == 0 and _ts_ist.second == 0)
            _entry_fmt = _ts_ist.strftime("%d %b %Y, %I:%M %p IST") if _has_time else _ts_ist.strftime("%d %b %Y")
            _hold_str = f"{_hold_days} {'day' if _hold_days == 1 else 'days'}"
        except Exception:
            pass
        _badge_col = "#10B981" if _net_pnl >= 0 else "#F43F5E"
        _net_sign = "+" if _net_pnl >= 0 else "-"
        st.markdown(
            f'<div style="background:#0B1324;border:1px solid #1E3A5F;border-left:4px solid {_badge_col};'
            f'border-radius:12px;padding:12px 14px;margin-bottom:10px;color:#E6EDF7;font-family:Inter,sans-serif;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">'
            f'<div><span style="font-size:17px;font-weight:800;color:#FFFFFF;">{_sym}</span>'
            f'<div style="font-size:11.5px;color:#93C5FD;margin-top:2px;">{_strat_label} · {_sec}</div></div>'
            f'<div style="font-size:12.5px;font-weight:700;color:{_badge_col};background:{_badge_col}22;'
            f'border:1px solid {_badge_col}55;padding:4px 10px;border-radius:999px;">'
            f'Net {_net_sign}{currency_sym}{abs(_net_pnl):,.2f} ({_net_pct:+.2f}%)</div></div></div>',
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.metric("Entry (IST)", _entry_fmt)
        m2.metric("Holding Days", _hold_str)
        m3, m4 = st.columns(2)
        m3.metric("Quantity", f"{_qty:g}")
        m4.metric("Entry Price", f"{currency_sym}{_entry:,.2f}")
        m5, m6 = st.columns(2)
        m5.metric("Live LTP", f"{currency_sym}{cur_ltp:,.2f}", f"{_gross_pct:+.2f}%")
        m6.metric("Current Value", f"{currency_sym}{_cur_val:,.2f}", f"Cost: {currency_sym}{_invested:,.2f}")
        m7, m8 = st.columns(2)
        m7.metric("Gross P&L", f"{'+' if _gross_pnl >= 0 else '-'}{currency_sym}{abs(_gross_pnl):,.2f}")
        m8.metric("Est. Delivery Charges", f"{currency_sym}{_tot_chg:,.2f}")
        m9, m10 = st.columns(2)
        m9.metric("Stop-Loss", f"{currency_sym}{_sl:,.2f}", f"{_sl_dist_pct:.2f}% from LTP")
        m10.metric("Target", f"{currency_sym}{_tp:,.2f}", f"{_tp_away_pct:+.2f}% away")
        m11, m12 = st.columns(2)
        m11.metric("Risk at SL", f"{currency_sym}{_risk_rs:,.2f}", f"{_risk_eq_pct:.2f}% of Equity")
        m12.metric("Current R-Multiple", _r_mult_str)
        st.caption(
            f"Charges breakdown ({'NSE Delivery' if _sym.endswith('.NS') else 'Standard'}): "
            f"Brokerage {currency_sym}{_bill['brokerage']:.2f} · STT {currency_sym}{_bill['stt']:.2f} · "
            f"Govt/Txn {currency_sym}{_bill['other_govt']:.2f} · DP {currency_sym}{_bill['dp_charge']:.2f}"
        )
        st.markdown(
            f'<a href="https://in.tradingview.com/chart/?symbol={tv_symbol}" target="_blank" rel="noopener noreferrer" '
            f'style="display:flex;align-items:center;justify-content:center;width:100%;box-sizing:border-box;'
            f'padding:9px 12px;margin-top:6px;border-radius:9px;text-decoration:none;'
            f'background:#131722;border:1px solid rgba(41,98,255,0.75);color:#FFFFFF;'
            f'font-family:Inter,sans-serif;font-size:13px;font-weight:700;">'
            f'{_tv_logo_img}<span>Open {tv_symbol} on TradingView</span></a>',
            unsafe_allow_html=True,
        )

    if hasattr(st, "dialog"):
        @st.dialog("Trade Details", width="small")
        def _open_trade_details_dialog(
            tr: Dict[str, Any],
            cur_ltp: float,
            currency_sym: str,
            eq_val: float,
            tv_symbol: str,
        ) -> None:
            _render_trade_details_content(tr, cur_ltp, currency_sym, eq_val, tv_symbol)
    else:
        def _open_trade_details_dialog(
            tr: Dict[str, Any],
            cur_ltp: float,
            currency_sym: str,
            eq_val: float,
            tv_symbol: str,
        ) -> None:
            with st.expander(f"ℹ️ Trade Details — {tr.get('ticker', '')}", expanded=True):
                _render_trade_details_content(tr, cur_ltp, currency_sym, eq_val, tv_symbol)

    st.subheader("Open Paper Positions")
    st.caption("Auto-GTT Active: SL ya Target touch hote hi position apne aap close hoke GitHub Cloud mein save ho jayegi (Manual Close bhi available hai).")
    if open_df.empty:
        st.caption("Zero open positions.")
    else:
        for _, r in open_df.iterrows():
            ltp = latest_prices.get(r["ticker"], float(r["entry_price"]))
            entry_v = float(r["entry_price"])
            qty_v = float(r["qty"])
            u_pnl = (ltp - entry_v) * qty_v
            u_pct = ((ltp - entry_v) / entry_v * 100.0) if entry_v > 0 else 0.0
            is_prof = u_pnl >= 0
            acc_col = "#10B981" if is_prof else "#F43F5E"
            _t_sym = str(r["ticker"])
            _spark_prices = (
                stock_data[_t_sym]["Close"].tail(20).tolist()
                if (_t_sym in stock_data and not stock_data[_t_sym].empty)
                else [entry_v, ltp]
            )
            _spark_svg = build_svg_sparkline(_spark_prices, acc_col, f"{_t_sym}_{r['id']}")
            _pnl_sign = "+" if u_pnl >= 0 else "-"
            c_info, c_ch, c_act = st.columns([3.5, 1, 1])
            _weak_badge = (
                '<span style="font-size:10px;font-weight:700;color:#F59E0B;background:rgba(245,158,11,0.16);border:1px solid rgba(245,158,11,0.45);padding:2px 7px;border-radius:999px;margin-left:6px;">⚠️ Sector Weak</span>'
                if str(r['sector']) in _weak_sectors_set
                else ''
            )
            _is_mom = "momentum" in str(r.get("setup", "")).lower()
            _strat_badge = '<span style="background:rgba(168,85,247,0.22);border:1px solid #A855F7;color:#E9D5FF;font-size:10px;padding:1px 6px;border-radius:99px;margin-left:6px;">🟣 Momentum</span>' if _is_mom else '<span style="background:rgba(59,130,246,0.18);border:1px solid #3B82F6;color:#BFDBFE;font-size:10px;padding:1px 6px;border-radius:99px;margin-left:6px;">🔵 Balanced</span>'
            _card_html = (
                f'<div style="background:linear-gradient(145deg, rgba(23, 37, 68, 0.62) 0%, rgba(10, 17, 34, 0.84) 100%);border:1px solid rgba(59, 130, 246, 0.34);border-left:4px solid {acc_col};border-radius:14px;padding:12px 14px;margin-bottom:6px;box-shadow:0 8px 22px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(147, 197, 253, 0.14);color:#E6EDF7;font-family:Inter,sans-serif;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">'
                f'<div><span style="font-size:15px;font-weight:800;color:#FFFFFF;letter-spacing:0.2px;">{_t_sym}</span>{_strat_badge}'
                f'<span style="font-size:11px;color:#93C5FD;margin-left:6px;">{r["sector"]} · Qty {qty_v}</span>{_weak_badge}</div>'
                f'<div style="font-size:12px;font-weight:700;color:{acc_col};background:{acc_col}22;border:1px solid {acc_col}55;padding:3px 10px;border-radius:999px;">{_pnl_sign}{curr}{abs(u_pnl):,.2f} ({u_pct:+.2f}%)</div>'
                f'</div>'
                f'<div style="font-size:12px;color:#CBD5E1;margin-top:5px;">LTP <b style="color:#FFFFFF;">{curr}{ltp:,.2f}</b> · Entry <b>{curr}{entry_v:,.2f}</b> · SL <b style="color:#F43F5E;">{curr}{float(r["stop_loss"]):,.2f}</b> · TP <b style="color:#10B981;">{curr}{float(r["target"]):,.2f}</b></div>'
                f'{_spark_svg}</div>'
            )
            c_info.markdown(_card_html, unsafe_allow_html=True)
            _tv_raw = str(r["ticker"]).strip()
            _tv_sym = (
                "NSE:" + _tv_raw[:-3].replace("&", "_").replace("-", "_")
                if _tv_raw.endswith(".NS")
                else ("NSE:NIFTY" if _tv_raw == "^NSEI" else ("NSE:BANKNIFTY" if _tv_raw == "^NSEBANK" else _tv_raw))
            )
            c_ch.markdown(
                f'<a href="https://in.tradingview.com/chart/?symbol={_tv_sym}" target="_blank" rel="noopener noreferrer" '
                f'style="display:flex;align-items:center;justify-content:center;width:100%;box-sizing:border-box;'
                f'padding:8px 10px;margin-bottom:6px;border-radius:8px;text-decoration:none;'
                f'background:#131722;border:1px solid rgba(41,98,255,0.65);color:#FFFFFF;'
                f'font-family:Inter,sans-serif;font-size:12.5px;font-weight:700;letter-spacing:0.1px;">'
                f'{_tv_logo_img}<span>Chart</span></a>',
                unsafe_allow_html=True,
            )
            if c_ch.button("ℹ️ Details", key=f"det_{r['id']}", width="stretch"):
                _open_trade_details_dialog(r.to_dict(), float(ltp), curr, float(virtual_equity), _tv_sym)
            if c_act.button("Close @ LTP" if is_admin else "🔒 Close @ LTP", key=f"close_{r['id']}", width="stretch", disabled=not is_admin):
                st.session_state["_confirm_close_id"] = int(r["id"])
            if st.session_state.get("_confirm_close_id") == int(r["id"]):
                st.warning(f"Confirm Close **{r['ticker']}** @ {curr}{ltp:,.2f} (Est. P&L: {curr}{u_pnl:+,.2f})?")
                cc1, cc2 = st.columns(2)
                if cc1.button("✅ Yes, Close", key=f"cl_yes_{r['id']}", width="stretch"):
                    st.session_state.pop("_confirm_close_id", None)
                    close_paper_trade(int(r["id"]), ltp)
                    try:
                        log_activity(
                            "MANUAL_CLOSE",
                            str(r["ticker"]),
                            f"Closed @ {curr}{ltp:,.2f} (Entry {curr}{r['entry_price']:,.2f})",
                            source="APP",
                        )
                    except Exception:
                        pass
                    st.rerun()
                if cc2.button("❌ Cancel", key=f"cl_no_{r['id']}", width="stretch"):
                    st.session_state.pop("_confirm_close_id", None)
                    st.rerun()

    # Maddy Trade Brain (Read-Only Observer, Live Health & SL Autopsy)
    with st.expander("🧠 Trade Brain (Live Health & SL Autopsy)", expanded=False):
        try:
            import trade_brain as _tb
            _tb_act = None
            try:
                _tb_act = fetch_activity_log(limit=100)
            except Exception:
                _tb_act = None
            _tb_rep = _tb.analyze_portfolio_health(
                trades_df=paper_df,
                market_data=stock_data,
                bench_df=nifty_df,
                scan_df=scan_df,
                regime=str(regime.get("regime", "NEUTRAL")),
                activity_df=_tb_act,
            )
            st.caption("Read-Only Self-Monitor: SL, TP, aur strategy math ko kabhi override nahi karta.")
            for _bl in _tb_rep.get("brain_lessons", []):
                st.markdown(f"- {_bl}")

            if _tb_rep.get("open_reports"):
                st.markdown("**Live Open Position Health**")
                for _op in _tb_rep["open_reports"]:
                    _flg = " · ".join(_op["flags"]) if _op["flags"] else "Trend & SL healthy"
                    st.markdown(
                        f"{_op['health_icon']} **{_op['ticker']}** (`{_op['strategy']}`) · "
                        f"`{_op['r_mult']:+.2f}R` · {_op['days_held']}d · SL `{_op['dist_sl_pct']:.1f}%` door · {_flg}"
                    )

            _tb_losses = [x for x in _tb_rep.get("closed_autopsies", []) if not x["is_win"]]
            if _tb_losses:
                st.markdown("**SL Autopsy (Kyun Gaya SL?)**")
                for _au in _tb_losses[:8]:
                    st.markdown(
                        f"- **{_au['ticker']}** ({_fmt_dmy(_au['exit_date'])}) · Net `{curr}{_au['net_pnl']:+,.2f}` · "
                        f"Reason: **{_au['primary_cause']}** — {_au['lesson']}"
                    )
            elif not _tb_rep.get("open_reports"):
                st.info("Abhi koi open trade ya SL loss nahi hai. Jaise hi trades chalenge, Brain exact tracking & autopsy yahan dikhayega.")
        except Exception as _tb_err:
            st.caption(f"Trade Brain standby: {_tb_err}")

    # Closed Trades + CSV Backup + Reset
    with st.expander(f"Closed Paper Trades ({len(closed_df)}) · Tax Bills & Cloud Journal"):
        if not closed_df.empty:
            st.markdown("**🧾 Real-Life Trade Contract Notes (Tax & Charges Bill)**")
            for _, cr in closed_df.head(10).iterrows():
                _t_c = str(cr.get("ticker", ""))
                _bill = compute_indian_delivery_bill(
                    entry_price=safe_float(cr.get("entry_price")),
                    exit_price=safe_float(cr.get("exit_price")),
                    qty=safe_float(cr.get("qty")),
                    is_nse=_t_c.endswith(".NS"),
                )
                _is_w = _bill["net_in_hand"] > 0
                _b_col = "#16a34a" if _is_w else "#ef4444"
                _b_res = "WIN" if _is_w else "LOSS"
                st.markdown(
                    f"""
                    <div style="background:#0B1324;border:1px solid #1E3A5F;border-top:3px solid {_b_col};border-radius:10px;padding:12px 14px;margin-bottom:10px;color:#d1d4dc;font-family:Inter,sans-serif;">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
                        <div>
                          <span style="font-size:14px;font-weight:700;color:#ffffff;">{_t_c}</span>
                          <span style="font-size:11px;color:#9598a1;margin-left:6px;">Qty {cr.get('qty')} · {_fmt_dmy(cr.get('exit_date',''))}</span>
                        </div>
                        <span style="font-size:11px;font-weight:700;padding:2px 9px;border-radius:999px;background:{_b_col}22;color:{_b_col};border:1px solid {_b_col}66;">{_b_res} · {_bill['net_pct']:+.2f}%</span>
                      </div>
                      <div style="font-size:12px;color:#9598a1;margin-top:5px;">
                        Buy <b>{curr}{safe_float(cr.get('entry_price')):,.2f}</b> → Sell <b>{curr}{safe_float(cr.get('exit_price')):,.2f}</b> ·
                        <span style="opacity:0.85;">{cr.get('setup','')}</span>
                      </div>
                      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 12px;font-size:12px;margin-top:8px;padding-top:8px;border-top:1px dashed #1E3A5F;">
                        <div>Gross P&L: <b style="color:#ffffff;">{curr}{_bill['gross_pnl']:+,.2f}</b></div>
                        <div>Brokerage: <b style="color:#26a69a;">{curr}{_bill['brokerage']:,.2f}</b></div>
                        <div>STT (0.1% B+S): <b style="color:#fb923c;">-{curr}{_bill['stt']:,.2f}</b></div>
                        <div>Stamp/Exch/GST: <b style="color:#fb923c;">-{curr}{_bill['other_govt']:,.2f}</b></div>
                        <div>CDSL DP Charge: <b style="color:#fb923c;">-{curr}{_bill['dp_charge']:,.2f}</b></div>
                        <div>Total Charges: <b style="color:#ef5350;">-{curr}{_bill['total_charges']:,.2f}</b></div>
                      </div>
                      <div style="margin-top:8px;padding-top:6px;border-top:1px solid #1E3A5F;display:flex;justify-content:space-between;font-size:13px;font-weight:700;">
                        <span style="color:#cbd5e1;">NET IN HAND (AFTER ALL TAXES)</span>
                        <span style="color:{_b_col};">{curr}{_bill['net_in_hand']:+,.2f}</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            _closed_disp = closed_df.copy()
            for _dcol in ("entry_date", "exit_date"):
                if _dcol in _closed_disp.columns:
                    _closed_disp[_dcol] = _closed_disp[_dcol].apply(_fmt_dmy)
            st.dataframe(_closed_disp, width="stretch", hide_index=True)
        if not paper_df.empty:
            st.download_button(
                "Download Paper Trade History (CSV)",
                data=paper_df.to_csv(index=False).encode("utf-8"),
                file_name="maddy_ai_paper_trades.csv",
                mime="text/csv",
            )
        st.divider()
        st.markdown("**Permanent Cloud Journal (Survives Reboots)**")
        c_sync1, c_sync2 = st.columns(2)
        if c_sync1.button("Save Journal to GitHub Cloud", width="stretch", disabled=not is_admin):
            ok_s, msg_s = push_journal_to_github(paper_df)
            if ok_s:
                st.success(msg_s)
            else:
                st.info(msg_s)
        if c_sync2.button("Restore from GitHub Cloud", width="stretch", disabled=not is_admin):
            cloud_df, msg_c = pull_journal_from_github()
            if cloud_df is not None:
                n_rest = restore_paper_trades_from_df(cloud_df)
                st.success(f"{msg_c} ({n_rest} trades loaded)")
                st.rerun()
            else:
                st.info(msg_c)

        uploaded_csv = st.file_uploader("Or Restore from Saved CSV Backup", type=["csv"], key="restore_csv", disabled=not is_admin)
        if uploaded_csv is not None:
            try:
                imp_df = pd.read_csv(uploaded_csv)
                n_imp = restore_paper_trades_from_df(imp_df)
                st.success(f"Restored {n_imp} trades from CSV!")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

        if st.button("Reset Paper Portfolio", disabled=not is_admin):
            st.session_state["_confirm_reset_db"] = True
        if st.session_state.get("_confirm_reset_db"):
            st.error("Confirm Reset ALL Paper Trades? Isse saara local paper history clear ho jayega!")
            cr1, cr2 = st.columns(2)
            if cr1.button("✅ Yes, Reset All", key="reset_yes", width="stretch"):
                st.session_state.pop("_confirm_reset_db", None)
                reset_paper_db()
                st.rerun()
            if cr2.button("❌ Cancel", key="reset_no", width="stretch"):
                st.session_state.pop("_confirm_reset_db", None)
                st.rerun()

    with st.expander("Activity History (Cloud & Bot Log)"):
        st.caption("Har Scan, Paper Buy, Manual Close, Auto-GTT Exit aur Telegram Alert ka timestamped record.")
        @st.cache_data(ttl=60, show_spinner=False)
        def _cached_activity_log():
            return fetch_activity_log(limit=40)
        act_df = _cached_activity_log()
        if not act_df.empty:
            st.dataframe(act_df, width="stretch", hide_index=True)
            st.download_button(
                "Download Activity Log (CSV)",
                data=act_df.to_csv(index=False).encode("utf-8"),
                file_name="maddy_ai_activity_log.csv",
                mime="text/csv",
            )
        else:
            st.caption("Abhi koi activity record nahi hai — agle trade ya bot run ke baad yahan dikhega.")


# ----------------------------------------------------------------------------
# TAB 6: 1-MINUTE DAILY MARKET BRIEFING (LINK-FREE, IN-APP READING)
# ----------------------------------------------------------------------------
with tab6:
    st.subheader(f"1-Minute Daily Briefing — {market_mode}")

    # Compute live movers & sector leaders for the plain-English briefing
    movers = []
    for t_mv, df_mv in stock_data.items():
        if len(df_mv) >= 2:
            c_now = safe_float(df_mv["Close"].iloc[-1])
            c_prev = safe_float(df_mv["Close"].iloc[-2])
            if c_prev > 0:
                chg_p = ((c_now - c_prev) / c_prev) * 100.0
                movers.append({"Ticker": t_mv, "Sector": get_sector(t_mv), "Price": round(c_now, 2), "Day%": round(chg_p, 2)})
    mv_df = pd.DataFrame(movers).sort_values(by="Day%", ascending=False) if movers else pd.DataFrame()

    sec_brief_df = compute_sector_strength(scan_df) if not scan_df.empty else pd.DataFrame()
    best_sec = f"{sec_brief_df.iloc[0]['Sector']} ({sec_brief_df.iloc[0]['Avg_RS%']:+.1f}%)" if not sec_brief_df.empty else "N/A"
    worst_sec = f"{sec_brief_df.iloc[-1]['Sector']} ({sec_brief_df.iloc[-1]['Avg_RS%']:+.1f}%)" if len(sec_brief_df) > 1 else "N/A"

    # 1. Executive 60-Second Verdict Box
    with st.container(border=True):
        st.markdown("#### Aaj Ka Market Summary (60 Seconds)")
        if regime["is_bullish"] and mood["score"] < 70:
            st.success(f"**Overall Mood:** Bullish & Healthy · {bench_name}: `{regime['close']:,.2f}` · MMI: `{mood['score']}/100 ({mood['zone']})`")
        elif regime["is_bullish"] and mood["score"] >= 70:
            st.warning(f"**Overall Mood:** Garam / Overheated · {bench_name}: `{regime['close']:,.2f}` · MMI: `{mood['score']}/100 ({mood['zone']})` — naye chase se bacho.")
        else:
            st.error(f"**Overall Mood:** Weak / Defensive · {bench_name}: `{regime['close']:,.2f}` · MMI: `{mood['score']}/100 ({mood['zone']})` — Cash / Gold Shield safe rakho.")

        st.markdown(
            f"- **Market Breadth:** `{br['above_ema50']} / {br['total']}` assets (`{br['pct_ema50']}%`) uptrend (`EMA50` ke upar) mein hain — *{br['label']}*.\n"
            f"- **Sabse Strong Sector:** **{best_sec}** &nbsp;|&nbsp; **Sabse Weak Sector:** **{worst_sec}**.\n"
            f"- **Action Tip:** {mood['tip']}"
        )

    # 2. Kisko Dekhna Chahiye (Watch/Strong) vs Kisko Avoid Karein (Weak)
    col_watch, col_avoid = st.columns(2)
    with col_watch:
        with st.container(border=True):
            st.markdown("#### 🟢 Kisko Dekhna Chahiye (Strongest)")
            if not scan_df.empty:
                strong_picks = scan_df[scan_df["Score"] >= 60].head(4)
                if strong_picks.empty:
                    strong_picks = scan_df.head(3)
                for _, r in strong_picks.iterrows():
                    st.markdown(
                        f"- **{r['Ticker']}** ({r['Sector']}) — Score **`{r['Score']}/100`**, RS `{r['RS_vs_Bench']:+.1f}%` · _{r['Setup']}_"
                    )
            else:
                st.caption("No scan data available.")

    with col_avoid:
        with st.container(border=True):
            st.markdown("#### 🔴 Kisko Avoid Karna Chahiye (Weakest)")
            if not scan_df.empty:
                weak_picks = scan_df.sort_values(by=["Score", "RS_vs_Bench"], ascending=[True, True]).head(4)
                for _, r in weak_picks.iterrows():
                    st.markdown(
                        f"- **{r['Ticker']}** ({r['Sector']}) — Score **`{r['Score']}/100`**, RS `{r['RS_vs_Bench']:+.1f}%` · _{r['Status']}_"
                    )
            else:
                st.caption("No scan data available.")

    if not mv_df.empty:
        mc1, mc2 = st.columns(2)
        with mc1:
            top_g = mv_df.head(3)
            g_str = " · ".join(f"**{r['Ticker']}** (`{r['Day%']:+.2f}%`)" for _, r in top_g.iterrows())
            st.info(f"**Aaj Ke Top Gainers:** {g_str}")
        with mc2:
            top_l = mv_df.tail(3).sort_values(by="Day%", ascending=True)
            l_str = " · ".join(f"**{r['Ticker']}** (`{r['Day%']:+.2f}%`)" for _, r in top_l.iterrows())
            st.warning(f"**Aaj Ke Top Losers:** {l_str}")

    st.divider()

    # 2.5 My Open Positions Breaking News (Targeted Hold Monitor)
    if not open_df.empty and not use_demo_mode:
        _held_syms = tuple(sorted(set(str(x) for x in open_df["ticker"].dropna().tolist())))
        if _held_syms:
            st.subheader(f"📌 My Open Positions News ({len(_held_syms)} Held)")
            _pos_news = fetch_open_positions_news(_held_syms)
            if _pos_news:
                for it in _pos_news:
                    _tc = "#ef5350" if it["tag"] == "CAUTION" else ("#26a69a" if it["tag"] == "POSITIVE" else "#94a3b8")
                    _tl = "CAUTION" if it["tag"] == "CAUTION" else ("POSITIVE" if it["tag"] == "POSITIVE" else "UPDATE")
                    st.markdown(
                        f"""
                        <div style="background:#0B1324;border:1px solid #1E3A5F;border-left:4px solid {_tc};border-radius:9px;padding:10px 12px;margin-bottom:8px;color:#e2e8f0;font-family:Inter,sans-serif;">
                          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
                            <span style="font-size:11px;font-weight:700;background:#162440;color:#ffffff;padding:2px 8px;border-radius:6px;">{it['ticker']}</span>
                            <span style="font-size:10px;font-weight:700;color:{_tc};background:{_tc}22;padding:2px 8px;border-radius:999px;">{_tl}</span>
                          </div>
                          <div style="font-size:13px;font-weight:600;color:#ffffff;">{it['title']}</div>
                          <div style="font-size:11px;color:#9598a1;margin-top:4px;">{it['publisher']} · {it['date']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Abhi aapke open stocks ke liye koi nayi breaking news nahi aayi hai.")
            st.divider()

    # 3. Important Market Updates (Link-Free Readable Cards!)
    st.subheader("Important Market Updates (No Links — Read Right Here)")
    if use_demo_mode:
        st.caption("Offline Demo Data Mode ON hai — live updates padhne ke liye sidebar mein Demo Mode OFF karo.")
    else:
        news_items = fetch_market_news_feed(market_mode)
        if news_items:
            with st.container(border=True):
                st.markdown("#### 🧠 AI News Brain & Theme Stock Radar")
                st.caption("News padh kar context samajhta hai aur watchlist stocks ko Maddy AI ke Quant Filter se cross-check karta hai (SL/Risk Gate kabhi override nahi hota).")
                nb_open_t = []
                try:
                    _pt_nb = load_paper_trades()
                    if _pt_nb is not None and not _pt_nb.empty:
                        nb_open_t = [str(x).strip() for x in _pt_nb[_pt_nb["status"].astype(str).str.upper() == "OPEN"]["ticker"].dropna().unique()]
                except Exception:
                    nb_open_t = []
                if st.button("🧠 Analyze News & Find Radar Stocks", key="btn_news_brain", use_container_width=True):
                    with st.spinner("News Brain headlines & watchlist analyze kar raha hai..."):
                        _nb_res = analyze_news_and_build_radar(
                            news_items=news_items,
                            open_tickers=nb_open_t,
                            scan_df=scan_df,
                            market_mode=market_mode,
                            mmi_score=float(mood.get("score", 50.0)),
                            regime_label=str(regime.get("label", "NEUTRAL")),
                        )
                        st.session_state["news_brain_result"] = _nb_res
                _nb_res = st.session_state.get("news_brain_result")
                if _nb_res:
                    if not _nb_res.get("ok"):
                        st.warning(f"News Brain fallback (keyword shield active): {_nb_res.get('error', 'AI key unavailable')}")
                    else:
                        _m_lbl = _nb_res.get("overall_mood", "MIXED")
                        if _m_lbl == "BULLISH":
                            st.success(f"**News Mood: {_m_lbl}** — {_nb_res.get('mood_reason', '')}")
                        elif _m_lbl == "BEARISH":
                            st.error(f"**News Mood: {_m_lbl}** — {_nb_res.get('mood_reason', '')}")
                        else:
                            st.info(f"**News Mood: {_m_lbl}** — {_nb_res.get('mood_reason', '')}")
                        if _nb_res.get("action_plan"):
                            st.markdown(f"**💡 Action Plan:** {_nb_res['action_plan']}")
                        nb_c1, nb_c2 = st.columns(2)
                        with nb_c1:
                            if _nb_res.get("key_risks"):
                                st.markdown("**⚠️ Key Risks**")
                                for _rk in _nb_res["key_risks"]:
                                    st.markdown(f"- {_rk}")
                        with nb_c2:
                            if _nb_res.get("upcoming_catalysts"):
                                st.markdown("**📅 Upcoming Catalysts**")
                                for _ct in _nb_res["upcoming_catalysts"]:
                                    st.markdown(f"- {_ct}")
                        _sec_imp = _nb_res.get("sector_impact") or []
                        if _sec_imp:
                            st.markdown("**🏭 Sector Impact**")
                            st.dataframe(pd.DataFrame(_sec_imp), hide_index=True, use_container_width=True)
                        _r_df = _nb_res.get("radar_df")
                        if isinstance(_r_df, pd.DataFrame) and not _r_df.empty:
                            st.markdown("**📡 Theme-Based Stock Radar (Quant Cross-Checked)**")
                            st.dataframe(_r_df, hide_index=True, use_container_width=True)
                        _ot_alerts = _nb_res.get("open_trade_alerts") or []
                        if _ot_alerts:
                            st.markdown("**🛡️ Open Trade News Alerts**")
                            st.dataframe(pd.DataFrame(_ot_alerts), hide_index=True, use_container_width=True)

            caut_n = sum(1 for x in news_items if x["tag"] == "CAUTION")
            pos_n = sum(1 for x in news_items if x["tag"] == "POSITIVE")
            st.caption(f"Quick Pulse: 🟢 {pos_n} Positive · 🔴 {caut_n} Caution · ⚪ {len(news_items) - pos_n - caut_n} Neutral")
            for item in news_items:
                tag_lbl = "🔴 CAUTION" if item["tag"] == "CAUTION" else ("🟢 POSITIVE" if item["tag"] == "POSITIVE" else "⚪ UPDATE")
                with st.container(border=True):
                    st.markdown(f"**{tag_lbl} · {item['title']}**")
                    if item.get("summary"):
                        st.write(item["summary"])
                    st.caption(f"{item['publisher']} · {item['date']}")
        else:
            st.caption("Abhi koi fresh update load nahi hui — thodi der baad Refresh dabao.")


# ----------------------------------------------------------------------------
# TAB 7: BUILT-IN GEMINI AI CO-PILOT ("ASK MADDY AI")
# ----------------------------------------------------------------------------
with tab7:
    st.subheader("🤖 Ask Maddy AI (Personal Quant Co-Pilot)")
    st.caption("Live MMI, Open/Closed Trades, 52-Stock Scanner aur Google News padh kar seedha Hinglish mein jawab.")

    if not is_ai_configured():
        st.info(
            "**1-Minute Free Setup:** Google AI Studio (`aistudio.google.com/apikey`) se apni free **Gemini API Key** copy karo "
            "aur Streamlit **Manage app → ⋮ → Settings → Secrets** mein ye line add karke Save kar do:\n\n"
            '```toml\nGEMINI_API_KEY = "AIza..."\n```'
        )
    elif not is_admin:
        st.warning("🔒 **View-Only Mode:** Sidebar (`>>`) mein apna **Admin PIN** daal kar **Ask Maddy AI** unlock karo.")
    else:
        if "maddy_ai_chat" not in st.session_state:
            st.session_state["maddy_ai_chat"] = []

        # 4 One-Tap Mobile Quick Questions
        q1, q2 = st.columns(2)
        q3, q4 = st.columns(2)
        quick_prompt = None
        if q1.button("📊 Mere Trades Ka Haal", key="ai_q1", width="stretch"):
            quick_prompt = "Mere saare open paper trades, Portfolio Heat aur Sector Exposure ka aaj ka honest review do — kya sab safe hai?"
        if q2.button("🛑 Last SL Kyun Hit Hua?", key="ai_q2", width="stretch"):
            quick_prompt = "Mera jo last SL ya loss trade close hua, wo kyun hit hua? Latest news aur technical reason dono simple Hinglish mein samjhao."
        if q3.button("🟡 Gold & Market Update", key="ai_q3", width="stretch"):
            quick_prompt = "Aaj Nifty 50, MMI aur Gold (GOLDBEES / global gold) ka kya haal chal raha hai? Upar jayega ya wait karna chahiye?"
        if q4.button("🎯 Naya Trade Loon Kya?", key="ai_q4", width="stretch"):
            quick_prompt = "Aaj ke READY signals, MMI, Portfolio Heat aur Sector Cap dekh kar honest batao — kya aaj koi naya Paper Buy lena chahiye ya rukna chahiye?"

        with st.form("maddy_ai_form", clear_on_submit=True):
            user_q = st.text_input(
                "Apna sawaal likho (e.g., Gold kyun upar gaya? TRENT hold karun?)",
                placeholder="Yahan apna sawaal likho...",
            )
            c_send, c_clr = st.columns([3, 1])
            submitted = c_send.form_submit_button("Ask Maddy AI", width="stretch")
            cleared = c_clr.form_submit_button("Clear", width="stretch")

        if cleared:
            st.session_state["maddy_ai_chat"] = []
            st.rerun()

        active_prompt = quick_prompt or (user_q.strip() if submitted and user_q.strip() else None)
        if active_prompt:
            with st.spinner("Maddy AI aapka live data aur news padh raha hai..."):
                _ai_news = [] if use_demo_mode else fetch_market_news_feed(market_mode)
                _live_ctx = build_live_context(
                    market_mode=market_mode,
                    curr=curr,
                    regime=regime,
                    mood=mood,
                    scan_df=scan_df,
                    paper_df=paper_df,
                    latest_prices=latest_prices,
                    capital=float(capital),
                    port_heat_pct=port_heat_pct,
                    sector_exp=sector_exp,
                    news_items=_ai_news,
                )
                ok_ai, ai_reply = ask_maddy_ai(
                    user_prompt=active_prompt,
                    context_text=_live_ctx,
                    chat_history=st.session_state["maddy_ai_chat"],
                )
            st.session_state["maddy_ai_chat"].append({"role": "user", "content": active_prompt})
            st.session_state["maddy_ai_chat"].append(
                {"role": "assistant", "content": ai_reply if ok_ai else f"⚠️ {ai_reply}"}
            )

        # Render conversation (newest exchange on top for effortless phone reading)
        if st.session_state["maddy_ai_chat"]:
            msgs = st.session_state["maddy_ai_chat"]
            pairs = [(msgs[i], msgs[i + 1]) for i in range(0, len(msgs) - 1, 2)]
            for p_idx, (u_msg, a_msg) in enumerate(reversed(pairs)):
                with st.container(border=True):
                    st.markdown(f"**🧑 You:** {u_msg['content']}")
                    st.markdown(f"**🤖 Maddy AI:**\n\n{a_msg['content']}")
                    _v_key = f"voice_play_{p_idx}_{len(pairs)}"
                    if st.button("🔊 Suno (Voice AI)", key=_v_key):
                        with st.spinner("Maddy AI voice ready kar raha hai..."):
                            _audio_bytes, _v_src = synthesize_voice_reply(str(a_msg["content"]))
                        if _audio_bytes:
                            st.audio(_audio_bytes, format="audio/mp3")
                            st.caption(f"🎙️ {_v_src}")
                        else:
                            st.caption(f"⚠️ {_v_src}")
        else:
            st.caption("Upar koi bhi 1-tap button dabao ya apna sawaal likh kar pucho!")


if st.session_state.pop("_jump_to_chart_tab", False):
    components.html(
        """
        <script>
        const tabs = window.parent.document.querySelectorAll('button[data-baseweb="tab"]');
        if (tabs && tabs.length > 1) {
            tabs[1].click();
        }
        </script>
        """,
        height=0,
    )
