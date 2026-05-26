import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def correlation_matrix(returns_dict: Dict[str, pd.Series]) -> pd.DataFrame:
    df = pd.DataFrame(returns_dict).dropna()
    if df.empty or df.shape[1] < 2:
        return pd.DataFrame()
    return df.corr()


def volatility_surface(df: pd.DataFrame, windows: List[int] = None) -> pd.DataFrame:
    if windows is None:
        windows = [5, 10, 20, 50, 100]
    df = df.copy()
    returns = df["close"].pct_change()
    result = pd.DataFrame(index=df.index)
    for w in windows:
        result[f"vol_{w}"] = returns.rolling(w).std() * np.sqrt(252)
    return result


def rolling_correlation(x: pd.Series, y: pd.Series, window: int = 60) -> pd.Series:
    combined = pd.concat([x, y], axis=1).dropna()
    if combined.empty:
        return pd.Series(dtype=float)
    return combined.iloc[:, 0].rolling(window).corr(combined.iloc[:, 1])


def rolling_beta(asset_returns: pd.Series, bench_returns: pd.Series, window: int = 60) -> pd.Series:
    cov = asset_returns.rolling(window).cov(bench_returns)
    var = bench_returns.rolling(window).var()
    return cov / var.replace(0, np.nan)


def distribution_analysis(returns: pd.Series) -> dict:
    clean = returns.dropna()
    if len(clean) < 10:
        return {}
    return {
        "mean": float(clean.mean()),
        "std": float(clean.std()),
        "skewness": float(stats.skew(clean)),
        "kurtosis": float(stats.kurtosis(clean)),
        "jarque_bera_pvalue": float(stats.jarque_bera(clean)[1]),
        "shapiro_pvalue": float(stats.shapiro(clean[-500:])[1]) if len(clean) <= 5000 else None,
        "percentile_1": float(np.percentile(clean, 1)),
        "percentile_5": float(np.percentile(clean, 5)),
        "percentile_50": float(np.percentile(clean, 50)),
        "percentile_95": float(np.percentile(clean, 95)),
        "percentile_99": float(np.percentile(clean, 99)),
    }


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
    df = df.copy()
    df["ret"] = df["close"].pct_change()
    df["vol"] = df["ret"].rolling(10).std()
    df["spread"] = (df["high"] - df["low"]) / df["close"]
    df["volume_z"] = (df["volume"] - df["volume"].rolling(50).mean()) / df["volume"].rolling(50).std()
    features = ["ret", "vol", "spread", "volume_z"]
    feature_df = df[features].dropna()
    if len(feature_df) < 20:
        return pd.Series(False, index=df.index)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_df)
    iso = IsolationForest(contamination=contamination, random_state=42)
    predictions = iso.fit_predict(scaled)
    anomaly_series = pd.Series(False, index=df.index)
    anomaly_series.loc[feature_df.index] = predictions == -1
    return anomaly_series


def market_regime_classify(df: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    df = df.copy()
    df["ret"] = df["close"].pct_change()
    df["rolling_vol"] = df["ret"].rolling(window).std()
    df["rolling_ret"] = df["ret"].rolling(window).mean()
    df["rolling_sr"] = df["rolling_ret"] / df["rolling_vol"].replace(0, np.nan) * np.sqrt(252)
    df["drawdown"] = df["close"] / df["close"].rolling(window).max() - 1
    conditions = [
        (df["rolling_sr"] > 1.0) & (df["drawdown"] > -0.05),
        (df["rolling_vol"] < df["rolling_vol"].expanding().quantile(0.3)),
        (df["drawdown"] < -0.15),
        (df["rolling_vol"] > df["rolling_vol"].expanding().quantile(0.7)),
    ]
    choices = ["bull_market", "low_vol_rally", "bear_decline", "high_vol_crisis"]
    df["regime"] = np.select(conditions, choices, default="neutral")
    return df


def heatmap_data(returns_dict: Dict[str, pd.Series], window: int = 60) -> pd.DataFrame:
    df = pd.DataFrame(returns_dict).dropna()
    if df.empty:
        return pd.DataFrame()
    rolling_corr = df.rolling(window).corr().dropna()
    if rolling_corr.empty:
        return df.corr()
    last_idx = rolling_corr.index.get_level_values(0)[-1]
    return rolling_corr.loc[last_idx].unstack()


def probability_cone(df: pd.DataFrame, lookback: int = 252, forward: int = 20) -> dict:
    returns = df["close"].pct_change().dropna()
    if len(returns) < lookback:
        lookback = len(returns) - 1
    hist_returns = returns.tail(lookback)
    mu = hist_returns.mean()
    sigma = hist_returns.std()
    last_price = float(df["close"].iloc[-1])
    t = np.arange(1, forward + 1)
    upper_95 = last_price * np.exp((mu - 0.5 * sigma**2) * t + 1.96 * sigma * np.sqrt(t))
    upper_68 = last_price * np.exp((mu - 0.5 * sigma**2) * t + 1.0 * sigma * np.sqrt(t))
    median = last_price * np.exp((mu - 0.5 * sigma**2) * t)
    lower_68 = last_price * np.exp((mu - 0.5 * sigma**2) * t - 1.0 * sigma * np.sqrt(t))
    lower_95 = last_price * np.exp((mu - 0.5 * sigma**2) * t - 1.96 * sigma * np.sqrt(t))
    return {
        "upper_95": upper_95.tolist(),
        "upper_68": upper_68.tolist(),
        "median": median.tolist(),
        "lower_68": lower_68.tolist(),
        "lower_95": lower_95.tolist(),
        "days": t.tolist(),
        "annual_vol": float(sigma * np.sqrt(252)),
        "expected_return": float(mu * 252),
    }


def tail_risk_analysis(returns: pd.Series, threshold: float = 0.02) -> dict:
    clean = returns.dropna()
    left_tail = clean[clean < -threshold]
    right_tail = clean[clean > threshold]
    return {
        "left_tail_count": len(left_tail),
        "left_tail_pct": len(left_tail) / len(clean) if len(clean) > 0 else 0,
        "right_tail_count": len(right_tail),
        "right_tail_pct": len(right_tail) / len(clean) if len(clean) > 0 else 0,
        "avg_left_tail": float(left_tail.mean()) if len(left_tail) > 0 else 0,
        "avg_right_tail": float(right_tail.mean()) if len(right_tail) > 0 else 0,
        "tail_ratio": len(right_tail) / len(left_tail) if len(left_tail) > 0 else float("inf"),
    }