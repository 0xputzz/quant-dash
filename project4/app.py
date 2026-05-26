import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import time

from config import TIMEFRAME_MAP, DashboardConfig
from ui.style import apply_theme
from ui.dashboard import render_sidebar, render_dashboard, render_watchlist_tab, render_statistics_tab
from ui.charts import candlestick_chart

from data.fetcher import fetch_ohlcv, fetch_info
from data.cache import cache_get, cache_set

from quant.models import run_full_analysis, generate_quant_summary, generate_composite_score
from quant.statistics import detect_anomalies

from orderflow.microstructure import micro_analysis_summary, estimate_volume_delta

from signals.engine import generate_signals, rank_signals
from signals.scoring import calculate_confidence


def main():
    apply_theme()

    # Header
    col_title, col_clock = st.columns([4, 1])
    with col_title:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:0;">
            <div style="font-size:1.6rem;font-weight:700;color:#E6EDF3;font-family:'Inter',sans-serif;">
                QUANT TERMINAL
            </div>
            <div style="background:#1C2128;padding:4px 12px;border-radius:12px;font-size:0.7rem;color:#8B949E;font-family:'JetBrains Mono',monospace;">
                v1.0.0
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_clock:
        st.markdown(f"""
        <div style="text-align:right;font-family:'JetBrains Mono',monospace;font-size:0.8rem;color:#8B949E;padding-top:8px;">
            {datetime.now().strftime('%H:%M:%S UTC')}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Sidebar
    (ticker, timeframe, refresh_rate, watchlist, asset_class,
     show_vwap, show_bollinger, show_sma, sma_periods,
     show_ema, ema_periods, enable_orderflow, enable_risk,
     enable_signals) = render_sidebar()

    # Map timeframe to yfinance format
    period_map = {
        "1m": ("1d", "1m"), "5m": ("5d", "5m"), "15m": ("7d", "15m"),
        "30m": ("15d", "30m"), "1h": ("30d", "1h"),
        "4h": ("90d", "1h"), "1d": ("1y", "1d"), "1wk": ("2y", "1wk"),
    }
    period, interval = period_map.get(timeframe, ("5d", "5m"))

    # Fetch data with caching
    cache_key = f"ohlcv_{ticker}_{period}_{interval}"
    df = cache_get(cache_key)
    if df is None:
        with st.spinner(f"Loading {ticker} data ({timeframe})..."):
            df = fetch_ohlcv(ticker, period=period, interval=interval)
        if not df.empty:
            cache_set(cache_key, df)

    if df.empty:
        st.error(f"No data available for {ticker}. Try a different ticker or timeframe.")
        st.stop()

    # Run quantitative analysis
    with st.spinner("Running quantitative models..."):
        df = run_full_analysis(df)
        info = fetch_info(ticker)
        quant_summary = generate_quant_summary(df, info)
        composite_score = generate_composite_score(df)

    # Store in session state
    if "analyzed_df" not in st.session_state:
        st.session_state.analyzed_df = df
    if "quant_summary" not in st.session_state:
        st.session_state.quant_summary = quant_summary
    if "composite_score" not in st.session_state:
        st.session_state.composite_score = composite_score

    st.session_state.analyzed_df = df
    st.session_state.quant_summary = quant_summary
    st.session_state.composite_score = composite_score
    st.session_state.watchlist = watchlist

    # Main tabs
    main_tab1, main_tab2, main_tab3 = st.tabs(["Dashboard", "Watchlist", "Statistics & Heatmaps"])

    with main_tab1:
        render_dashboard(
            df, ticker, info, quant_summary, composite_score,
            enable_orderflow=enable_orderflow,
            enable_risk=enable_risk,
            enable_signals=enable_signals,
        )

    with main_tab2:
        render_watchlist_tab(watchlist)

    with main_tab3:
        render_statistics_tab(df, watchlist)

    # Footer
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption(f"Last update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    with col2:
        st.caption(f"Data: Yahoo Finance | {asset_class}")
    with col3:
        st.caption("For educational purposes. Not financial advice.")

    # Auto-refresh
    if refresh_rate > 0:
        time.sleep(refresh_rate)
        st.rerun()


if __name__ == "__main__":
    main()