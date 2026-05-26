import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, coint
from scipy.optimize import minimize
from typing import Tuple, Optional, Dict


def add_vwap(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not {"high", "low", "close", "volume"}.issubset(df.columns):
        return df
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    cum_pv = (typical_price * df["volume"]).cumsum()
    cum_vol = df["volume"].cumsum()
    df["vwap"] = cum_pv / cum_vol.replace(0, np.nan)
    df["price_to_vwap"] = df["close"] / df["vwap"] - 1
    df["above_vwap"] = df["close"] > df["vwap"]
    return df


def vwap_zscore(df: pd.DataFrame, window: int = 20) -> pd.Series:
    vwap_diff = df["close"] - df["vwap"]
    return vwap_diff.rolling(window).apply(
        lambda x: (x.iloc[-1] - x.mean()) / x.std() if x.std() > 0 else 0
    )


def mean_reversion_signal(df: pd.DataFrame, lookback: int = 20, entry_z: float = 2.0) -> pd.DataFrame:
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(lookback).mean()
    df["rolling_std"] = df["close"].rolling(lookback).std()
    df["z_score"] = (df["close"] - df["rolling_mean"]) / df["rolling_std"].replace(0, np.nan)
    df["mr_signal"] = 0
    df.loc[df["z_score"] > entry_z, "mr_signal"] = -1  # overbought -> short
    df.loc[df["z_score"] < -entry_z, "mr_signal"] = 1   # oversold -> long
    df.loc[df["z_score"].abs() < 0.5, "mr_signal"] = 0  # exit
    df["mean_reversion_score"] = df["z_score"].abs().clip(0, 4) / 4 * 100
    return df


def momentum_signal(df: pd.DataFrame, fast: int = 12, slow: int = 26) -> pd.DataFrame:
    df = df.copy()
    df["roc"] = df["close"].pct_change(fast)
    df["momentum_score"] = df["close"].pct_change(slow).rank(pct=True) * 100
    df["mom_signal"] = 0
    df.loc[(df["roc"] > 0.01) & (df["close"] > df["close"].rolling(slow).mean()), "mom_signal"] = 1
    df.loc[(df["roc"] < -0.01) & (df["close"] < df["close"].rolling(slow).mean()), "mom_signal"] = -1
    return df


def volatility_breakout(df: pd.DataFrame, lookback: int = 20, multiplier: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    df["atr"] = add_atr(df)["atr"]
    df["hh"] = df["high"].rolling(lookback).max()
    df["ll"] = df["low"].rolling(lookback).min()
    df["range"] = df["hh"] - df["ll"]
    df["vol_breakout_up"] = df["close"] > df["hh"] + (df["atr"] * multiplier)
    df["vol_breakout_down"] = df["close"] < df["ll"] - (df["atr"] * multiplier)
    df["vb_signal"] = 0
    df.loc[df["vol_breakout_up"], "vb_signal"] = 1
    df.loc[df["vol_breakout_down"], "vb_signal"] = -1
    df["vol_breakout_score"] = ((df["close"] - df["ll"]) / df["range"].replace(0, np.nan) * 100).clip(0, 100)
    return df


def trend_following(df: pd.DataFrame, fast: int = 20, slow: int = 50) -> pd.DataFrame:
    df = df.copy()
    df["sma_fast"] = df["close"].rolling(fast).mean()
    df["sma_slow"] = df["close"].rolling(slow).mean()
    df["trend_strength"] = abs(df["sma_fast"] - df["sma_slow"]) / df["sma_slow"]
    slope = df["sma_slow"].diff(fast)
    df["trend_direction"] = np.sign(slope)
    df["tf_signal"] = 0
    df.loc[(df["sma_fast"] > df["sma_slow"]) & (df["trend_direction"] > 0), "tf_signal"] = 1
    df.loc[(df["sma_fast"] < df["sma_slow"]) & (df["trend_direction"] < 0), "tf_signal"] = -1
    df["trend_score"] = (df["trend_strength"] * 100).clip(0, 100)
    return df


def add_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["tr"] = np.maximum(
        df["high"] - df["low"],
        np.maximum(
            abs(df["high"] - df["close"].shift(1)),
            abs(df["low"] - df["close"].shift(1))
        )
    )
    df["up_move"] = df["high"] - df["high"].shift(1)
    df["down_move"] = df["low"].shift(1) - df["low"]
    df["plus_dm"] = np.where((df["up_move"] > df["down_move"]) & (df["up_move"] > 0), df["up_move"], 0)
    df["minus_dm"] = np.where((df["down_move"] > df["up_move"]) & (df["down_move"] > 0), df["down_move"], 0)
    atr = df["tr"].ewm(alpha=1/period, adjust=False).mean()
    plus_di = 100 * df["plus_dm"].ewm(alpha=1/period, adjust=False).mean() / atr.replace(0, np.nan)
    minus_di = 100 * df["minus_dm"].ewm(alpha=1/period, adjust=False).mean() / atr.replace(0, np.nan)
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/period, adjust=False).mean()
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["tr"] = np.maximum(
        df["high"] - df["low"],
        np.maximum(
            abs(df["high"] - df["close"].shift(1)),
            abs(df["low"] - df["close"].shift(1))
        )
    )
    df["atr"] = df["tr"].ewm(alpha=1/period, adjust=False).mean()
    df["atr_pct"] = df["atr"] / df["close"] * 100
    df["atr_expanding"] = df["high"].rolling(20).max() - df["low"].rolling(20).min()
    return df


def regime_detection(df: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    df = df.copy()
    df["ret"] = df["close"].pct_change()
    df["rolling_ret"] = df["ret"].rolling(window).mean()
    df["rolling_vol"] = df["ret"].rolling(window).std()
    long_term_vol = df["ret"].expanding().std()
    conditions = [
        (df["rolling_vol"] < df["rolling_vol"].expanding().mean() * 0.5),
        (df["rolling_ret"] > df["rolling_vol"]),
        (df["rolling_ret"] < -df["rolling_vol"]),
        (df["rolling_vol"] > long_term_vol * 1.5),
    ]
    choices = ["low_volatility", "bullish_trending", "bearish_trending", "high_volatility"]
    df["regime"] = np.select(conditions, choices, default="ranging")
    regime_score = {r: i * 25 for i, r in enumerate(choices)}
    df["regime_score"] = df["regime"].map(regime_score).fillna(50)
    return df


def kalman_filter_estimate(prices: pd.Series, delta: float = 1e-4, r: float = 1.0) -> pd.Series:
    x = prices.iloc[0]
    p = 1.0
    estimates = [x]
    for i in range(1, len(prices)):
        p = p + delta * delta
        k = p / (p + r)
        x = x + k * (prices.iloc[i] - x)
        p = (1 - k) * p
        estimates.append(x)
    return pd.Series(estimates, index=prices.index)


def test_cointegration(y: pd.Series, x: pd.Series) -> dict:
    clean = pd.concat([y, x], axis=1).dropna()
    if len(clean) < 50:
        return {"cointegrated": False, "pvalue": 1.0, "hedge_ratio": 0, "spread": None}
    score, pvalue, _ = coint(clean.iloc[:, 0], clean.iloc[:, 1])
    from statsmodels.api import OLS, add_constant
    model = OLS(clean.iloc[:, 0], add_constant(clean.iloc[:, 1])).fit()
    hedge_ratio = model.params.iloc[1]
    spread = clean.iloc[:, 0] - hedge_ratio * clean.iloc[:, 1]
    spread_z = (spread - spread.mean()) / spread.std()
    return {
        "cointegrated": pvalue < 0.05,
        "pvalue": float(pvalue),
        "hedge_ratio": float(hedge_ratio),
        "spread": spread,
        "spread_zscore": spread_z.iloc[-1] if len(spread_z) > 0 else 0,
        "half_life": estimate_half_life(spread),
    }


def estimate_half_life(spread: pd.Series, max_lag: int = 5) -> float:
    spread = spread.dropna()
    from statsmodels.api import OLS, add_constant
    y = spread.diff().dropna()
    if len(y) < 10:
        return np.inf
    x = spread.shift(1).loc[y.index]
    model = OLS(y, add_constant(x)).fit()
    slope = model.params.iloc[1]
    if slope >= 0:
        return np.inf
    return -np.log(2) / slope


def bollinger_bands(df: pd.DataFrame, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    df = df.copy()
    df["bb_mid"] = df["close"].rolling(period).mean()
    rolling_std = df["close"].rolling(period).std()
    df["bb_upper"] = df["bb_mid"] + std * rolling_std
    df["bb_lower"] = df["bb_mid"] - std * rolling_std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"] * 100
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-10)
    df["bb_squeeze"] = df["bb_width"] < df["bb_width"].rolling(50).quantile(0.1)
    return df


def rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi_signal"] = 0
    df.loc[df["rsi"] < 30, "rsi_signal"] = 1
    df.loc[df["rsi"] > 70, "rsi_signal"] = -1
    return df


def macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = df["close"].ewm(span=fast, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd"] = df["ema_fast"] - df["ema_slow"]
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_cross"] = 0
    df.loc[(df["macd"] > df["macd_signal"]) & (df["macd"].shift(1) <= df["macd_signal"].shift(1)), "macd_cross"] = 1
    df.loc[(df["macd"] < df["macd_signal"]) & (df["macd"].shift(1) >= df["macd_signal"].shift(1)), "macd_cross"] = -1
    return df


def volume_profile_analysis(df: pd.DataFrame, bins: int = 30) -> pd.DataFrame:
    df = df.copy()
    price_range = df["high"].max() - df["low"].min()
    if price_range == 0:
        df["vp_poc"] = df["close"].iloc[-1]
        df["vp_val"] = df["close"].iloc[-1]
        df["vp_vah"] = df["close"].iloc[-1]
        return df
    bin_width = price_range / bins
    df["price_bin"] = ((df["close"] - df["low"].min()) / bin_width).astype(int).clip(0, bins - 1)
    volume_by_bin = df.groupby("price_bin")["volume"].sum()
    if volume_by_bin.empty:
        return df
    poc_bin = volume_by_bin.idxmax()
    poc_price = df["low"].min() + (poc_bin + 0.5) * bin_width
    total_volume = volume_by_bin.sum()
    cum_vol = 0
    value_area_low = df["low"].min()
    value_area_high = df["high"].max()
    for bin_idx in sorted(volume_by_bin.index):
        cum_vol += volume_by_bin[bin_idx]
        if cum_vol >= total_volume * 0.05:
            value_area_low = df["low"].min() + bin_idx * bin_width
            break
    cum_vol = 0
    for bin_idx in sorted(volume_by_bin.index, reverse=True):
        cum_vol += volume_by_bin[bin_idx]
        if cum_vol >= total_volume * 0.05:
            value_area_high = df["low"].min() + (bin_idx + 1) * bin_width
            break
    df["vp_poc"] = poc_price
    df["vp_val"] = value_area_low
    df["vp_vah"] = value_area_high
    df["in_value_area"] = (df["close"] >= value_area_low) & (df["close"] <= value_area_high)
    return df