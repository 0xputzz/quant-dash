import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import List, Optional
from config import COLORS


def candlestick_chart(df: pd.DataFrame, title: str = "Price Chart",
                      show_volume: bool = True,
                      show_vwap: bool = False,
                      show_bollinger: bool = False,
                      show_sma: bool = False,
                      sma_periods: List[int] = None,
                      show_ema: bool = False,
                      ema_periods: List[int] = None,
                      anomalies: pd.Series = None,
                      height: int = 600) -> go.Figure:
    if df.empty:
        return go.Figure()
    rows = 3 if show_volume else 1
    row_heights = [0.5, 0.25, 0.25] if show_volume else [1.0]
    fig = make_subplots(
        rows=rows, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=row_heights,
        subplot_titles=(title,) if not show_volume else (title, "", ""),
    )
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="Price",
            increasing_line_color=COLORS["accent_green"],
            decreasing_line_color=COLORS["accent_red"],
            increasing_fillcolor=COLORS["accent_green"],
            decreasing_fillcolor=COLORS["accent_red"],
        ),
        row=1, col=1,
    )
    # VWAP
    if show_vwap and "vwap" in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df["vwap"], mode="lines",
                       line=dict(color=COLORS["accent_yellow"], width=1.5, dash="dot"),
                       name="VWAP"),
            row=1, col=1,
        )
    # Bollinger
    if show_bollinger and "bb_upper" in df.columns and "bb_lower" in df.columns:
        bb_color = "rgba(168, 85, 247, 0.3)"
        x_indices = df.index
        fig.add_trace(
            go.Scatter(x=x_indices, y=df["bb_upper"], mode="lines",
                       line=dict(color=COLORS["accent_purple"], width=0.5),
                       name="BB Upper", showlegend=True),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=x_indices, y=df["bb_lower"], mode="lines",
                       line=dict(color=COLORS["accent_purple"], width=0.5),
                       name="BB Lower", fill="tonexty", fillcolor=bb_color,
                       showlegend=True),
            row=1, col=1,
        )
    # SMAs
    if show_sma and sma_periods:
        sma_colors = ["#FF6B6B", "#4ECDC4", "#FFE66D"]
        for i, period in enumerate(sma_periods):
            col = f"sma_{period}"
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df[col], mode="lines",
                               line=dict(color=sma_colors[i % len(sma_colors)], width=1.2, dash="dash"),
                               name=f"SMA {period}"),
                    row=1, col=1,
                )
    # EMAs
    if show_ema and ema_periods:
        ema_colors = ["#FF9F43", "#00D2D3"]
        for i, period in enumerate(ema_periods):
            col = f"ema_{period}"
            if col in df.columns:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df[col], mode="lines",
                               line=dict(color=ema_colors[i % len(ema_colors)], width=1.2),
                               name=f"EMA {period}"),
                    row=1, col=1,
                )
    # Anomaly markers
    if anomalies is not None and anomalies.any():
        anomaly_points = df.index[anomalies.values]
        anomaly_prices = df["high"].loc[anomaly_points] * 1.002
        fig.add_trace(
            go.Scatter(x=anomaly_points, y=anomaly_prices, mode="markers",
                       marker=dict(symbol="triangle-down", size=10, color=COLORS["accent_red"],
                                   line=dict(width=1, color="white")),
                       name="Anomaly"),
            row=1, col=1,
        )
    # Volume bars
    if show_volume and "volume" in df.columns:
        colors = [
            COLORS["accent_green"] if close >= open_ else COLORS["accent_red"]
            for open_, close in zip(df["open"], df["close"])
        ]
        fig.add_trace(
            go.Bar(x=df.index, y=df["volume"], name="Volume",
                   marker_color=colors, opacity=0.6),
            row=2, col=1,
        )
        # Volume MA
        if len(df) > 20:
            vol_ma = df["volume"].rolling(20).mean()
            fig.add_trace(
                go.Scatter(x=df.index, y=vol_ma, mode="lines",
                           line=dict(color=COLORS["accent_blue"], width=1),
                           name="Vol MA20"),
                row=2, col=1,
            )
    # MACD
    if show_volume and "macd" in df.columns and "macd_signal" in df.columns:
        fig.add_trace(
            go.Bar(x=df.index, y=df["macd_hist"], name="MACD Hist",
                   marker_color=[
                       COLORS["accent_green"] if v >= 0 else COLORS["accent_red"]
                       for v in df["macd_hist"]
                   ], opacity=0.7),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["macd"], mode="lines",
                       line=dict(color=COLORS["accent_blue"], width=1.2), name="MACD"),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["macd_signal"], mode="lines",
                       line=dict(color=COLORS["accent_yellow"], width=1), name="Signal"),
            row=3, col=1,
        )
    # Layout
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(
            orientation="h", yanchor="top", y=1.12, xanchor="left", x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=COLORS["text_secondary"]),
        ),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor=COLORS["bg_card"],
            font_size=11,
            font_family="JetBrains Mono, monospace",
        ),
        font=dict(color=COLORS["text_secondary"], family="JetBrains Mono, monospace"),
    )
    fig.update_xaxes(
        showgrid=True, gridcolor="rgba(48,54,61,0.3)", zeroline=False,
        color=COLORS["text_secondary"],
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="rgba(48,54,61,0.3)", zeroline=False,
        color=COLORS["text_secondary"],
    )
    return fig


def rsi_chart(df: pd.DataFrame, height: int = 200) -> go.Figure:
    if df.empty or "rsi" not in df.columns:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df.index, y=df["rsi"], mode="lines",
                   line=dict(color=COLORS["accent_purple"], width=1.5),
                   name="RSI", fill="tozeroy",
                   fillcolor="rgba(168,85,247,0.1)")
    )
    fig.add_hline(y=70, line_dash="dash", line_color=COLORS["accent_red"], line_width=1)
    fig.add_hline(y=30, line_dash="dash", line_color=COLORS["accent_green"], line_width=1)
    fig.add_hline(y=50, line_dash="dot", line_color=COLORS["text_secondary"], line_width=0.5)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=5, b=10),
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor="rgba(48,54,61,0.3)", zeroline=False),
        yaxis=dict(range=[0, 100], showgrid=True, gridcolor="rgba(48,54,61,0.3)", zeroline=False),
        font=dict(color=COLORS["text_secondary"]),
    )
    return fig


def volume_profile_chart(df: pd.DataFrame, bins: int = 30, height: int = 400) -> go.Figure:
    if df.empty or "close" not in df.columns or "volume" not in df.columns:
        return go.Figure()
    df = df.tail(200)
    price_range = df["high"].max() - df["low"].min()
    if price_range == 0:
        return go.Figure()
    bin_width = price_range / bins
    df["price_bin"] = ((df["close"] - df["low"].min()) / bin_width).astype(int).clip(0, bins - 1)
    volume_by_bin = df.groupby("price_bin")["volume"].sum()
    bin_prices = [df["low"].min() + (i + 0.5) * bin_width for i in range(bins)]
    volumes = [int(volume_by_bin.get(i, 0)) for i in range(bins)]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(x=volumes, y=bin_prices, orientation="h",
               marker=dict(
                   color=volumes,
                   colorscale=[[0, "rgba(30,144,255,0.3)"], [0.5, "rgba(30,144,255,0.6)"], [1, COLORS["accent_blue"]]],
                   showscale=False,
               ),
               name="Volume Profile")
    )
    # POC line
    if volumes:
        max_vol_idx = np.argmax(volumes)
        poc_price = bin_prices[max_vol_idx]
        fig.add_hline(y=poc_price, line_dash="dash", line_color=COLORS["accent_cyan"],
                      line_width=1.5, annotation_text=f"POC: {poc_price:.2f}")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=5, b=10),
        showlegend=False,
        xaxis=dict(title="Volume", showgrid=True, gridcolor="rgba(48,54,61,0.3)"),
        yaxis=dict(title="Price", showgrid=True, gridcolor="rgba(48,54,61,0.3)", zeroline=False),
        font=dict(color=COLORS["text_secondary"]),
    )
    return fig


def correlation_heatmap(corr_df: pd.DataFrame, height: int = 400) -> go.Figure:
    if corr_df.empty:
        return go.Figure()
    fig = go.Figure(data=go.Heatmap(
        z=corr_df.values,
        x=corr_df.columns.tolist(),
        y=corr_df.index.tolist(),
        colorscale=["#FF4757", "#1C2128", "#00FF88"],
        zmin=-1, zmax=1,
        text=np.round(corr_df.values, 2),
        texttemplate="%{text}",
        textfont={"color": COLORS["text_primary"], "size": 10, "family": "JetBrains Mono"},
        hoverongaps=False,
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=5, b=10),
        xaxis=dict(tickangle=45, showgrid=False),
        yaxis=dict(showgrid=False),
        font=dict(color=COLORS["text_secondary"]),
    )
    return fig


def volume_delta_chart(df: pd.DataFrame, height: int = 300) -> go.Figure:
    df_check = df.copy()
    if "delta" not in df_check.columns:
        return go.Figure()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         vertical_spacing=0.02, row_heights=[0.6, 0.4])
    # Cumulative delta
    fig.add_trace(
        go.Scatter(x=df_check.index, y=df_check["cumulative_delta"], mode="lines",
                   line=dict(color=COLORS["accent_cyan"], width=1.5),
                   name="Cumulative Delta", fill="tozeroy",
                   fillcolor="rgba(0,212,255,0.1)"),
        row=1, col=1,
    )
    # Delta bars
    colors = [
        COLORS["accent_green"] if v >= 0 else COLORS["accent_red"]
        for v in df_check["delta"]
    ]
    fig.add_trace(
        go.Bar(x=df_check.index, y=df_check["delta"], name="Delta",
               marker_color=colors, opacity=0.7),
        row=2, col=1,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=5, b=10),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=1.15, x=0),
        font=dict(color=COLORS["text_secondary"]),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(48,54,61,0.3)", row=1, col=1)
    fig.update_xaxes(showgrid=True, gridcolor="rgba(48,54,61,0.3)", row=2, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(48,54,61,0.3)", row=1, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(48,54,61,0.3)", row=2, col=1)
    return fig


def probability_cone_chart(cone_data: dict, height: int = 400) -> go.Figure:
    if not cone_data:
        return go.Figure()
    fig = go.Figure()
    days = cone_data["days"]
    fig.add_trace(go.Scatter(
        x=days, y=cone_data["upper_95"], mode="lines",
        line=dict(color="rgba(30,144,255,0.2)", width=0),
        name="95% Upper", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=days, y=cone_data["lower_95"], mode="lines",
        line=dict(color="rgba(30,144,255,0.2)", width=0),
        name="95% Lower", fill="tonexty", fillcolor="rgba(30,144,255,0.1)",
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=days, y=cone_data["upper_68"], mode="lines",
        line=dict(color="rgba(30,144,255,0.4)", width=0),
        name="68% Upper", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=days, y=cone_data["lower_68"], mode="lines",
        line=dict(color="rgba(30,144,255,0.4)", width=0),
        name="68% Lower", fill="tonexty", fillcolor="rgba(30,144,255,0.15)",
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=days, y=cone_data["median"], mode="lines",
        line=dict(color=COLORS["accent_blue"], width=2, dash="dash"),
        name="Median Forecast",
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=5, b=10),
        font=dict(color=COLORS["text_secondary"]),
        xaxis=dict(showgrid=True, gridcolor="rgba(48,54,61,0.3)", title="Days Forward"),
        yaxis=dict(showgrid=True, gridcolor="rgba(48,54,61,0.3)", title="Price"),
    )
    return fig


def returns_distribution(returns: pd.Series, height: int = 350) -> go.Figure:
    clean = returns.dropna()
    if len(clean) < 5:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=clean, nbinsx=50,
        marker=dict(
            color=clean.values,
            colorscale=[
                [0, COLORS["accent_red"]],
                [0.5, COLORS["accent_yellow"]],
                [1, COLORS["accent_green"]],
            ],
            showscale=False,
        ),
        opacity=0.7,
        name="Returns Distribution",
    ))
    # Normal curve
    from scipy import stats
    x_range = np.linspace(clean.min(), clean.max(), 100)
    pdf = stats.norm.pdf(x_range, clean.mean(), clean.std())
    scale = len(clean) * (clean.max() - clean.min()) / 50
    fig.add_trace(go.Scatter(
        x=x_range, y=pdf * scale,
        mode="lines", line=dict(color=COLORS["accent_blue"], width=1.5, dash="dash"),
        name="Normal Distribution",
    ))
    fig.add_vline(x=0, line_dash="dot", line_color=COLORS["text_secondary"], line_width=0.5)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=5, b=10),
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=1.12),
        font=dict(color=COLORS["text_secondary"]),
        xaxis=dict(title="Return", showgrid=True, gridcolor="rgba(48,54,61,0.3)"),
        yaxis=dict(title="Frequency", showgrid=True, gridcolor="rgba(48,54,61,0.3)"),
    )
    return fig


def regime_gauge(current_regime: str, height: int = 250) -> go.Figure:
    regimes = ["low_volatility", "bullish_trending", "ranging", "bearish_trending", "high_volatility"]
    values = [1, 3, 2, 1, 3]
    colors = [COLORS["accent_green"], COLORS["accent_blue"], COLORS["accent_yellow"],
              COLORS["accent_red"], COLORS["accent_red"]]
    current_idx = regimes.index(current_regime) if current_regime in regimes else 2
    current_val = values[current_idx]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=regimes, y=values,
        marker_color=colors, opacity=0.5,
        name="Regime Distribution",
    ))
    fig.add_trace(go.Scatter(
        x=[regimes[current_idx]], y=[current_val],
        mode="markers",
        marker=dict(size=15, color=COLORS["accent_cyan"], line=dict(width=2, color="white")),
        name=f"Current: {current_regime}",
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=5, b=10),
        showlegend=False,
        xaxis=dict(showgrid=False, tickangle=30),
        yaxis=dict(showgrid=False, showticklabels=False),
        font=dict(color=COLORS["text_secondary"]),
    )
    return fig