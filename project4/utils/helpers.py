import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Tuple


def rolling_sharpe(returns: pd.Series, window: int = 252, rf: float = 0.0) -> pd.Series:
    excess = returns - rf / 252
    return (excess.rolling(window).mean() / excess.rolling(window).std()) * np.sqrt(252)


def rolling_beta(asset_returns: pd.Series, benchmark_returns: pd.Series, window: int = 60) -> pd.Series:
    cov = asset_returns.rolling(window).cov(benchmark_returns)
    var = benchmark_returns.rolling(window).var()
    return cov / var.replace(0, np.nan)


def calculate_var(returns: pd.Series, confidence: float = 0.95) -> float:
    return float(np.percentile(returns.dropna(), (1 - confidence) * 100))


def calculate_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    var = calculate_var(returns, confidence)
    return float(returns[returns <= var].mean())


def calculate_max_drawdown(cumulative: pd.Series) -> Tuple[float, datetime, datetime]:
    rolling_max = cumulative.expanding().max()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_dd = drawdown.min()
    end_idx = drawdown.idxmin()
    peak_idx = cumulative[:end_idx].idxmax()
    return float(max_dd), peak_idx, end_idx


def calculate_kelly_fraction(win_rate: float, avg_win: float, avg_loss: float) -> float:
    b = abs(avg_win / avg_loss) if avg_loss != 0 else 0
    p = win_rate
    q = 1 - p
    kelly = p - (q / b) if b != 0 else 0
    return max(0.0, min(kelly, 0.5))


def zscore(series: pd.Series, window: int = 20) -> pd.Series:
    roll_mean = series.rolling(window).mean()
    roll_std = series.rolling(window).std()
    return (series - roll_mean) / roll_std.replace(0, np.nan)


def detect_market_regime(returns: pd.Series, window: int = 60) -> str:
    if len(returns) < window:
        return "insufficient_data"
    vol = returns.tail(window).std()
    ret = returns.tail(window).mean()
    if vol < returns.std() * 0.5:
        return "low_volatility"
    if ret > vol:
        return "bullish_trending"
    if ret < -vol:
        return "bearish_trending"
    if vol > returns.std() * 1.5:
        return "high_volatility"
    return "ranging"


def format_number(n: float, decimals: int = 2) -> str:
    if abs(n) >= 1e9:
        return f"${n/1e9:.{decimals}f}B"
    if abs(n) >= 1e6:
        return f"${n/1e6:.{decimals}f}M"
    if abs(n) >= 1e3:
        return f"${n/1e3:.{decimals}f}K"
    return f"${n:.{decimals}f}"


def format_pct(n: float) -> str:
    return f"{n*100:+.2f}%"


def safe_div(a, b, default=0.0):
    return a / b if b != 0 else default