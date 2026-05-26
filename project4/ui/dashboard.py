import streamlit as st
import pandas as pd
from typing import Dict, List
from config import PRESET_ASSETS, COLORS
from data.fetcher import fetch_multi_ohlcv, fetch_bulk_info
from quant.models import run_full_analysis, generate_composite_score
from signals.engine import generate_signals, rank_signals


def render_sidebar() -> tuple:
    st.sidebar.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">
        <div style="width:8px;height:8px;background:#00FF88;border-radius:50%;"></div>
        <h2 style="margin:0;font-size:1.2rem;">QUANT TERMINAL</h2>
    </div>
    """, unsafe_allow_html=True)

    asset_class = st.sidebar.selectbox(
        "Asset Class",
        list(PRESET_ASSETS.keys()),
        index=0,
    )
    assets = PRESET_ASSETS[asset_class]
    ticker_options = list(assets.keys())
    default_idx = 0

    search_term = st.sidebar.text_input("Search Asset", placeholder="Type ticker or name...",
                                        label_visibility="collapsed")
    if search_term:
        filtered = {k: v for k, v in assets.items()
                    if search_term.upper() in k.upper() or search_term.lower() in v.lower()}
        if not filtered:
            try:
                filtered = {search_term.upper(): search_term.upper()}
            except Exception:
                filtered = assets
    else:
        filtered = assets
    ticker_options = list(filtered.keys())
    default_idx = min(0, len(ticker_options) - 1)

    ticker = st.sidebar.selectbox(
        "Primary Ticker",
        ticker_options,
        index=default_idx,
        format_func=lambda t: f"{t} - {filtered.get(t, t)}",
    )

    st.sidebar.markdown("---")
    timeframe = st.sidebar.selectbox(
        "Timeframe",
        ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1wk"],
        index=1,
    )
    refresh_rate = st.sidebar.slider("Refresh (sec)", 1, 60, 5)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Watchlist")
    watchlist_defaults = list(assets.keys())[:8]
    watchlist_input = st.sidebar.text_area(
        "Tickers (one per line)",
        value="\n".join(watchlist_defaults),
        height=150,
    )
    watchlist = [t.strip() for t in watchlist_input.split("\n") if t.strip()]

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Indicators")
    with st.sidebar.expander("Chart Indicators", expanded=False):
        show_vwap = st.checkbox("VWAP", value=True)
        show_bollinger = st.checkbox("Bollinger Bands", value=True)
        show_sma = st.checkbox("Moving Averages", value=True)
        sma_periods = st.multiselect("SMA Periods", [20, 50, 200], default=[20, 50]) if show_sma else []
        show_ema = st.checkbox("EMA", value=True)
        ema_periods = st.multiselect("EMA Periods", [9, 20], default=[9, 20]) if show_ema else []

    with st.sidebar.expander("Quant Models", expanded=False):
        enable_orderflow = st.checkbox("Order Flow Analysis", value=True)
        enable_risk = st.checkbox("Risk Metrics", value=True)
        enable_signals = st.checkbox("AI Signals", value=True)

    st.sidebar.markdown("---")
    st.sidebar.caption("Data delayed. For educational purposes only.")

    return (ticker, timeframe, refresh_rate, watchlist, asset_class,
            show_vwap, show_bollinger, show_sma, sma_periods, show_ema, ema_periods,
            enable_orderflow, enable_risk, enable_signals)


def render_watchlist_tab(watchlist: List[str]):
    if not watchlist:
        st.info("Add tickers to your watchlist in the sidebar.")
        return
    with st.spinner("Loading watchlist data..."):
        data = fetch_multi_ohlcv(watchlist, period="1d", interval="5m")
        info = fetch_bulk_info(watchlist)
    cols = st.columns(3)
    for i, ticker in enumerate(watchlist):
        df = data.get(ticker, pd.DataFrame())
        ticker_info = info.get(ticker, {})
        with cols[i % 3]:
            _render_watchlist_card(ticker, df, ticker_info)


def _render_watchlist_card(ticker: str, df: pd.DataFrame, info: dict):
    if df.empty:
        st.markdown(f"**{ticker}** - No data")
        return
    last_close = float(df["close"].iloc[-1])
    prev_close = float(df["close"].iloc[-2]) if len(df) > 1 else last_close
    change = last_close - prev_close
    change_pct = change / prev_close * 100 if prev_close != 0 else 0
    color = COLORS["accent_green"] if change >= 0 else COLORS["accent_red"]
    with st.container():
        st.markdown(f"""
        <div style="background:{COLORS['bg_card']};border:1px solid {COLORS['border']};
                    border-radius:8px;padding:12px;margin-bottom:8px;">
            <div style="font-weight:700;color:{COLORS['text_primary']};font-size:0.9rem;">{ticker}</div>
            <div style="font-size:0.7rem;color:{COLORS['text_secondary']};margin-bottom:4px;">{info.get('name','')}</div>
            <div style="font-size:1.3rem;font-weight:600;color:{COLORS['text_primary']};font-family:monospace;">
                ${last_close:.2f}
            </div>
            <span style="color:{color};font-size:0.85rem;font-family:monospace;">
                {'+' if change >= 0 else ''}{change:.2f} ({change_pct:+.2f}%)
            </span>
        </div>
        """, unsafe_allow_html=True)


def render_dashboard(analyzed_df: pd.DataFrame, ticker: str, info: dict,
                     quant_summary: dict, composite_score: dict,
                     enable_orderflow: bool = True, enable_risk: bool = True,
                     enable_signals: bool = True):
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview", "Quant Analysis", "Order Flow",
        "Risk & Stats", "Signals & AI"
    ])
    with tab1:
        _render_overview(analyzed_df, ticker, info, quant_summary, composite_score)
    with tab2:
        _render_quant_analysis(analyzed_df)
    with tab3:
        if enable_orderflow:
            _render_orderflow(analyzed_df)
        else:
            st.info("Enable Order Flow Analysis in sidebar.")
    with tab4:
        if enable_risk:
            _render_risk_stats(analyzed_df, ticker)
        else:
            st.info("Enable Risk Metrics in sidebar.")
    with tab5:
        if enable_signals:
            _render_signals(analyzed_df, ticker, quant_summary, composite_score)
        else:
            st.info("Enable AI Signals in sidebar.")


def _render_overview(df: pd.DataFrame, ticker: str, info: dict,
                     summary: dict, composite: dict):
    price = summary.get("price", 0)
    change_pct = summary.get("change_pct", 0)
    change_sign = "+" if change_pct >= 0 else ""
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Price", f"${price:.2f}", f"{change_sign}{change_pct*100:.2f}%")
    with col2:
        vol = summary.get("volume", 0)
        st.metric("Volume", f"{vol/1e6:.1f}M" if vol > 1e6 else f"{vol:,.0f}")
    with col3:
        rsi = summary.get("rsi", 50)
        rsi_delta = f"{'Overbought' if rsi > 70 else 'Oversold' if rsi < 30 else 'Neutral'}"
        st.metric("RSI", f"{rsi:.0f}", rsi_delta)
    with col4:
        regime = summary.get("regime", "ranging")
        st.metric("Regime", regime.replace("_", " ").title())
    with col5:
        bull = composite.get("bull_score", 50)
        conf = composite.get("confidence", 0)
        st.metric("Bull Score", f"{bull:.0f}/100", f"{conf:.0f}% conf")
    from ui.charts import candlestick_chart, rsi_chart
    chart = candlestick_chart(
        df, title=f"{ticker} - {info.get('name', ticker)}",
        show_volume=True, show_vwap=True, show_bollinger=True,
        show_sma=True, sma_periods=[20, 50],
        show_ema=True, ema_periods=[9, 20],
    )
    st.plotly_chart(chart, use_container_width=True)
    col_rsi, col_macd = st.columns(2)
    with col_rsi:
        st.plotly_chart(rsi_chart(df), use_container_width=True)
    with col_macd:
        if "macd" in df.columns:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Bar(x=df.index, y=df["macd_hist"],
                          marker_color=["#00FF88" if v >= 0 else "#FF4757" for v in df["macd_hist"]],
                          opacity=0.6, name="MACD Hist"))
            fig.add_trace(go.Scatter(x=df.index, y=df["macd"], mode="lines",
                          line=dict(color="#1E90FF", width=1.2), name="MACD"))
            fig.add_trace(go.Scatter(x=df.index, y=df["macd_signal"], mode="lines",
                          line=dict(color="#FFC107", width=1), name="Signal"))
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", height=250,
                              margin=dict(l=10,r=10,t=20,b=10),
                              showlegend=True, legend=dict(orientation="h",y=1.15),
                              font=dict(color="#8B949E"))
            st.plotly_chart(fig, use_container_width=True)


def _render_quant_analysis(df: pd.DataFrame):
    st.markdown("### Quantitative Models")
    with st.expander("VWAP Analysis", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**VWAP (Volume Weighted Average Price)**")
            st.markdown("- Institutional benchmark for execution quality")
            st.markdown("- Above VWAP = bullish momentum")
            st.markdown("- Below VWAP = bearish pressure")
        with col2:
            if "vwap" in df.columns and "price_to_vwap" in df.columns:
                last_vwap = float(df["vwap"].iloc[-1])
                last_close = float(df["close"].iloc[-1])
                dev = float(df["price_to_vwap"].iloc[-1]) * 100
                above = last_close > last_vwap
                st.metric("VWAP", f"${last_vwap:.2f}",
                          f"{dev:+.2f}% {'above' if above else 'below'}")
    with st.expander("Mean Reversion", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Z-Score Mean Reversion**")
            st.markdown("- Buys when oversold (Z < -2)")
            st.markdown("- Sells when overbought (Z > +2)")
            st.markdown("- Exit when Z-score returns to 0")
        with col2:
            if "z_score" in df.columns:
                z = float(df["z_score"].iloc[-1])
                signal = "BUY" if z < -2 else ("SELL" if z > 2 else "HOLD")
                st.metric("Z-Score", f"{z:.2f}", signal)
    with st.expander("Momentum & Trend Following", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            if "roc" in df.columns:
                st.metric("ROC (12)", f"{float(df['roc'].iloc[-1])*100:.2f}%")
        with col2:
            if "trend_score" in df.columns:
                st.metric("Trend Score", f"{float(df['trend_score'].iloc[-1]):.0f}/100")
        with col3:
            if "adx" in df.columns:
                adx_val = float(df["adx"].iloc[-1])
                adx_label = "Strong" if adx_val > 40 else ("Moderate" if adx_val > 25 else "Weak")
                st.metric("ADX", f"{adx_val:.0f}", adx_label)
    with st.expander("Kalman Filter & Cointegration", expanded=False):
        if "kalman_estimate" in df.columns:
            residual = float(df["kalman_residual"].iloc[-1]) if "kalman_residual" in df.columns else 0
            st.metric("Kalman Residual", f"{residual:.4f}",
                      "Overvalued" if residual > 0 else "Undervalued")
            st.caption("Kalman filter smooths noisy price observations into a latent trend estimate. "
                       "Residual = observed - estimated. Positive = above fair value.")
    with st.expander("Volume Profile", expanded=False):
        from ui.charts import volume_profile_chart
        st.plotly_chart(volume_profile_chart(df), use_container_width=True)
        if "vp_poc" in df.columns:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("POC", f"${float(df['vp_poc'].iloc[-1]):.2f}")
            with c2:
                st.metric("VAH", f"${float(df['vp_vah'].iloc[-1]):.2f}")
            with c3:
                st.metric("VAL", f"${float(df['vp_val'].iloc[-1]):.2f}")


def _render_orderflow(df: pd.DataFrame):
    from orderflow.microstructure import micro_analysis_summary
    analysis = micro_analysis_summary(df)
    st.markdown("### Order Flow & Market Microstructure")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        net_delta = analysis.get("net_delta", 0)
        delta_color = "green" if net_delta > 0 else "red"
        st.markdown(f"**Net Delta:** <span style='color:{delta_color}'>{net_delta:,.0f}</span>", unsafe_allow_html=True)
    with col2:
        bp = analysis.get("buy_pressure", 0.5)
        st.markdown(f"**Buy Pressure:** {bp:.1%}")
    with col3:
        regime = analysis.get("smart_money_regime", "neutral")
        st.markdown(f"**Smart Money:** {regime.replace('_', ' ').title()}")
    with col4:
        divergence = analysis.get("delta_divergence", "none")
        st.markdown(f"**Divergence:** {divergence.replace('_', ' ').title()}")
    from ui.charts import volume_delta_chart
    df_with_delta = df.copy()
    from orderflow.microstructure import estimate_volume_delta, buy_sell_pressure
    df_with_delta = estimate_volume_delta(df_with_delta)
    df_with_delta = buy_sell_pressure(df_with_delta)
    st.plotly_chart(volume_delta_chart(df_with_delta), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Volume Delta Interpretation:**
        - **Positive Delta** = Aggressive buying (lift the offer)
        - **Negative Delta** = Aggressive selling (hit the bid)
        - **Diverging Delta** = Delta rising while price falling = bullish absorption
        - **Confirming Delta** = Delta moving with price = trend continuation
        """)
    with col2:
        data = []
        total_vol = df["volume"].tail(20).sum()
        est_buy = analysis.get("buy_pressure", 0.5) * total_vol
        est_sell = total_vol - est_buy
        data.append({"Metric": "Est. Buy Vol", "Value": f"{est_buy:,.0f}"})
        data.append({"Metric": "Est. Sell Vol", "Value": f"{est_sell:,.0f}"})
        data.append({"Metric": "Buy/Sell Ratio", "Value": f"{analysis.get('buy_pressure', 0.5) / analysis.get('sell_pressure', 0.5):.2f}" if analysis.get('sell_pressure', 0) else "N/A"})
        data.append({"Metric": "Absorption", "Value": str(analysis.get("absorption_signals", 0))})
        data.append({"Metric": "Distribution", "Value": str(analysis.get("distribution_signals", 0))})
        st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)


def _render_risk_stats(df: pd.DataFrame, ticker: str):
    from quant.risk import sharpe_ratio, sortino_ratio, calmar_ratio, var_historical, cvar
    from quant.risk import max_drawdown, value_at_risk_decomposition, estimate_position_size
    from quant.statistics import distribution_analysis, tail_risk_analysis, probability_cone
    returns = df["close"].pct_change().dropna()
    cumulative = (1 + returns).cumprod()
    st.markdown("### Risk & Performance Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        sr = sharpe_ratio(returns)
        st.metric("Sharpe", f"{sr.get('sharpe_ratio', 0):.2f}")
    with col2:
        st.metric("Sortino", f"{sortino_ratio(returns):.2f}")
    with col3:
        dd = max_drawdown(cumulative)
        st.metric("Max DD", f"{dd['max_drawdown']:.1%}")
    with col4:
        var95 = var_historical(returns, 0.95)
        st.metric("VaR 95%", f"{var95:.2%}")
    with col5:
        st.metric("CVaR 95%", f"{cvar(returns, 0.95):.2%}")
    st.markdown("---")
    tab_r1, tab_r2, tab_r3 = st.tabs(["Risk Decomposition", "Distribution", "Position Sizing"])
    with tab_r1:
        var_decomp = value_at_risk_decomposition(returns)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Value at Risk**")
            st.markdown(f"VaR 95% (Hist): {var_decomp['var_95_hist']:.3%}")
            st.markdown(f"VaR 99% (Hist): {var_decomp['var_99_hist']:.3%}")
        with col2:
            st.markdown("**Parametric VaR**")
            st.markdown(f"VaR 95% (Param): {var_decomp['var_95_param']:.3%}")
            st.markdown(f"VaR 99% (Param): {var_decomp['var_99_param']:.3%}")
        with col3:
            st.markdown("**Conditional VaR**")
            st.markdown(f"CVaR 95%: {var_decomp['cvar_95']:.3%}")
            st.markdown(f"CVaR 99%: {var_decomp['cvar_99']:.3%}")
        st.markdown(f"**Max Drawdown:** {var_decomp['max_drawdown']:.2%}")
    with tab_r2:
        from ui.charts import returns_distribution, probability_cone_chart
        dist = distribution_analysis(returns)
        tail = tail_risk_analysis(returns)
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(returns_distribution(returns), use_container_width=True)
        with col2:
            st.markdown("**Distribution Stats**")
            st.markdown(f"Skewness: {dist.get('skewness', 0):.3f}")
            st.markdown(f"Kurtosis: {dist.get('kurtosis', 0):.3f}")
            st.markdown(f"Left Tail Events: {tail.get('left_tail_count', 0)} ({tail.get('left_tail_pct', 0):.1%})")
            st.markdown(f"Right Tail Events: {tail.get('right_tail_count', 0)} ({tail.get('right_tail_pct', 0):.1%})")
            st.markdown(f"Tail Ratio: {tail.get('tail_ratio', 'N/A')}")
        cone = probability_cone(df)
        if cone:
            st.plotly_chart(probability_cone_chart(cone), use_container_width=True)
    with tab_r3:
        if len(returns) > 10:
            vol = returns.std()
            price = float(df["close"].iloc[-1])
            pos = estimate_position_size(100000, price, vol, max_risk_pct=0.02, stop_loss_pct=0.02)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Position Size", f"{pos['position_size_shares']} shares")
            with col2:
                st.metric("Position Value", f"${pos['position_value']:,.0f}")
            with col3:
                st.metric("Portfolio %", f"{pos['position_pct']:.1%}")
            st.markdown("""
            **Kelly Criterion Position Sizing:**
            - Based on 2% max risk per trade
            - Uses ATR-based stop loss when available
            - Falls back to volatility-based risk estimation
            """)


def _render_signals(df: pd.DataFrame, ticker: str, summary: dict, composite: dict):
    from signals.engine import generate_signals as gen_sigs
    from signals.scoring import calculate_confidence, trend_strength_score, volatility_warning
    signals = gen_sigs(df, ticker)
    confidence = calculate_confidence(df)
    trend = trend_strength_score(df)
    vol_warn = volatility_warning(df)
    st.markdown("### AI Signal Engine")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if signals:
            s = signals[0]
            color = "green" if s.signal_type == "buy" else ("red" if s.signal_type == "sell" else "orange")
            st.markdown(f"**Signal:** <span style='font-size:1.2rem;color:{color};font-weight:700'>{s.signal_type.upper()}</span>", unsafe_allow_html=True)
        else:
            st.metric("Signal", "No Data")
    with col2:
        st.metric("Confidence", f"{confidence.composite:.0f}%")
    with col3:
        st.metric("Grade", confidence.grade,
                  delta=f"{'A' if confidence.grade in ['A','B'] else 'D'}")
    with col4:
        vol_level = vol_warn.get("level", "normal")
        st.metric("Vol Risk", vol_level.title())
    if signals:
        sig = signals[0]
        with st.expander("Signal Details", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Reasons:** ")
                for r in sig.reasons:
                    st.markdown(f"- {r}")
                st.markdown(f"**Risk Level:** {sig.risk_level.upper()}")
                if sig.suggested_stop:
                    st.markdown(f"**Suggested Stop:** ${sig.suggested_stop:.2f}")
                if sig.suggested_target:
                    st.markdown(f"**Suggested Target:** ${sig.suggested_target:.2f}")
            with col2:
                st.markdown("**Model Scores:**")
                model_df = pd.DataFrame({
                    "Model": list(sig.model_scores.keys()),
                    "Score": [f"{v:.2f}" for v in sig.model_scores.values()],
                })
                st.dataframe(model_df, use_container_width=True, hide_index=True)
    st.markdown("---")
    st.markdown("### Confidence Breakdown")
    components = ["Technical", "Quantitative", "Order Flow", "Trend", "Volatility"]
    scores = [confidence.technical, confidence.quantitative, confidence.orderflow,
              confidence.trend_strength, 100 - confidence.volatility_risk]
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=components, y=scores,
        marker_color=[
            "#00FF88" if s > 60 else ("#FF4757" if s < 40 else "#FFC107")
            for s in scores
        ],
        text=[f"{s:.0f}" for s in scores],
        textposition="auto",
        textfont=dict(color="white", size=12),
    ))
    fig.add_hline(y=50, line_dash="dot", line_color="#8B949E")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=250,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        yaxis=dict(range=[0, 100], title="Score"),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"**Volatility:** {vol_warn.get('message', '')}")
    st.markdown(f"**Trend:** {trend.get('description', '')} ({trend.get('direction', 'neutral').title()})")


def render_statistics_tab(df: pd.DataFrame, watchlist: list):
    st.markdown("### Statistical Engine")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Correlation Matrix**")
        if len(watchlist) > 1:
            from data.fetcher import fetch_multi_ohlcv
            watch_data = fetch_multi_ohlcv(watchlist[:10], period="5d", interval="30m")
            returns_dict = {}
            for ticker, data in watch_data.items():
                if not data.empty and "close" in data.columns:
                    returns_dict[ticker] = data["close"].pct_change().dropna()
            if len(returns_dict) > 1:
                from quant.statistics import correlation_matrix
                corr_df = correlation_matrix(returns_dict)
                from ui.charts import correlation_heatmap
                st.plotly_chart(correlation_heatmap(corr_df), use_container_width=True)
            else:
                st.info("Need multiple assets for correlation.")
    with col2:
        st.markdown("**Market Regime**")
        if "regime" in df.columns:
            from ui.charts import regime_gauge
            current_regime = df["regime"].iloc[-1]
            st.plotly_chart(regime_gauge(current_regime), use_container_width=True)
    st.markdown("---")
    st.markdown("### Anomaly Detection")
    from quant.statistics import detect_anomalies
    anomalies = detect_anomalies(df)
    anomaly_count = int(anomalies.sum()) if hasattr(anomalies, 'sum') else 0
    st.markdown(f"**Anomalies Detected:** {anomaly_count}")
    if anomaly_count > 0:
        st.markdown("Isolation Forest detected unusual price/volume patterns:")
        anomaly_points = df.index[anomalies.values]
        anomaly_df = pd.DataFrame({
            "Time": anomaly_points,
            "Close": df["close"].loc[anomaly_points].round(2),
            "Volume": df["volume"].loc[anomaly_points].astype(int),
        }).tail(10)
        st.dataframe(anomaly_df, use_container_width=True)
    st.markdown("**Volatility Surface**")
    from quant.statistics import volatility_surface
    vol_surface = volatility_surface(df)
    if not vol_surface.empty:
        import plotly.graph_objects as go
        fig = go.Figure()
        for col in vol_surface.columns:
            fig.add_trace(go.Scatter(
                x=vol_surface.index, y=vol_surface[col],
                mode="lines", name=col, line=dict(width=1.5),
            ))
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", height=350,
            margin=dict(l=10,r=10,t=10,b=10),
            font=dict(color="#8B949E"),
            yaxis_tickformat=".1%",
        )
        st.plotly_chart(fig, use_container_width=True)