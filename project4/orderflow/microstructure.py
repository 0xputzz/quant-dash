import numpy as np
import pandas as pd
from typing import Dict, Tuple


def estimate_volume_delta(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not {"open", "high", "low", "close", "volume"}.issubset(df.columns):
        df["delta"] = 0
        df["cumulative_delta"] = 0
        return df
    high_low_range = df["high"] - df["low"]
    close_open_range = df["close"] - df["open"]
    buy_volume = np.where(
        high_low_range > 0,
        df["volume"] * (
            (df["close"] - df["low"]) - (df["high"] - df["close"])
        ) / high_low_range + df["volume"] * 0.5,
        df["volume"] * 0.5
    )
    sell_volume = df["volume"] - buy_volume
    df["buy_volume"] = buy_volume.astype(int)
    df["sell_volume"] = sell_volume.astype(int)
    df["delta"] = df["buy_volume"] - df["sell_volume"]
    df["cumulative_delta"] = df["delta"].cumsum()
    df["delta_pct"] = df["delta"] / df["volume"].replace(0, np.nan) * 100
    return df


def buy_sell_pressure(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    df = df.copy()
    if "delta" not in df.columns:
        df = estimate_volume_delta(df)
    df["buy_pressure"] = df["buy_volume"].rolling(window).sum() / df["volume"].rolling(window).sum()
    df["sell_pressure"] = df["sell_volume"].rolling(window).sum() / df["volume"].rolling(window).sum()
    df["pressure_ratio"] = df["buy_pressure"] / df["sell_pressure"].replace(0, np.nan)
    conditions = [
        df["pressure_ratio"] > 1.5,
        df["pressure_ratio"] > 1.0,
        df["pressure_ratio"] > 0.67,
        df["pressure_ratio"] <= 0.67,
    ]
    choices = ["strong_buying", "moderate_buying", "moderate_selling", "strong_selling"]
    df["pressure_regime"] = np.select(conditions, choices, default="neutral")
    return df


def liquidity_zones(df: pd.DataFrame, threshold: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    df["volume_ma"] = df["volume"].rolling(50).mean()
    df["volume_std"] = df["volume"].rolling(50).std()
    df["volume_z"] = (df["volume"] - df["volume_ma"]) / df["volume_std"].replace(0, np.nan)
    df["high_volume_node"] = df["volume_z"] > threshold
    df["liquidity_zone"] = False
    if "high_volume_node" in df.columns:
        hvn_indices = df.index[df["high_volume_node"]].tolist()
        for idx in hvn_indices:
            pos = df.index.get_loc(idx)
            start = max(0, pos - 5)
            end = min(len(df) - 1, pos + 5)
            df.iloc[start:end+1, df.columns.get_loc("liquidity_zone")] = True
    df["support_zone"] = df["low"].rolling(20).min()
    df["resistance_zone"] = df["high"].rolling(20).max()
    return df


def order_flow_imbalance(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = df.copy()
    if "delta" not in df.columns:
        df = estimate_volume_delta(df)
    df["delta_sma"] = df["delta"].rolling(window).mean()
    df["delta_std"] = df["delta"].rolling(window).std()
    df["delta_zscore"] = (df["delta"] - df["delta_sma"]) / df["delta_std"].replace(0, np.nan)
    df["imbalance_signal"] = 0
    df.loc[df["delta_zscore"] > 2, "imbalance_signal"] = 1
    df.loc[df["delta_zscore"] < -2, "imbalance_signal"] = -1
    df["gamma_imbalance"] = df["delta_zscore"].rolling(5).apply(
        lambda x: x.autocorr(lag=1) if len(x) > 2 else 0
    )
    return df


def absorption_detection(df: pd.DataFrame, volume_mult: float = 1.5, price_range: float = 0.003) -> pd.DataFrame:
    df = df.copy()
    df["prev_close"] = df["close"].shift(1)
    df["price_change"] = abs(df["close"] - df["prev_close"]) / df["prev_close"]
    avg_vol = df["volume"].rolling(50).mean()
    df["absorption"] = (
        (df["volume"] > avg_vol * volume_mult) &
        (df["price_change"] < price_range) &
        (df["close"] > df["open"])  # high vol but price not dropping = absorption
    )
    df["distribution"] = (
        (df["volume"] > avg_vol * volume_mult) &
        (df["price_change"] < price_range) &
        (df["close"] < df["open"])  # high vol but price not rising = distribution
    )
    return df


def fake_breakout_detection(df: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
    df = df.copy()
    df["rolling_high"] = df["high"].rolling(20).max()
    df["rolling_low"] = df["low"].rolling(20).min()
    df["breakout_up"] = (df["high"] > df["rolling_high"].shift(1)) & (df["close"] < df["open"])
    df["breakout_down"] = (df["low"] < df["rolling_low"].shift(1)) & (df["close"] > df["open"])
    df["fake_breakout_up"] = df["breakout_up"] & (
        df["close"].shift(-3).fillna(df["close"]) < df["rolling_high"]
    )
    df["fake_breakout_down"] = df["breakout_down"] & (
        df["close"].shift(-3).fillna(df["close"]) > df["rolling_low"]
    )
    return df


def smart_money_index(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    df = df.copy()
    df["range"] = df["high"] - df["low"]
    df["close_position"] = (df["close"] - df["low"]) / df["range"].replace(0, np.nan)
    df["sm_activity"] = df["close_position"] * df["volume"]
    df["sm_index"] = df["sm_activity"].rolling(window).sum() / df["volume"].rolling(window).sum()
    conditions = [
        df["sm_index"] > 0.65,
        df["sm_index"] > 0.5,
        df["sm_index"] < 0.35,
        df["sm_index"] <= 0.5,
    ]
    choices = ["accumulation", "mild_buying", "distribution", "mild_selling"]
    df["sm_regime"] = np.select(conditions, choices, default="neutral")
    return df


def micro_analysis_summary(df: pd.DataFrame) -> Dict:
    if df.empty or len(df) < 20:
        return {}
    df = df.copy()
    df = estimate_volume_delta(df)
    df = buy_sell_pressure(df)
    df = order_flow_imbalance(df)
    df = absorption_detection(df)
    df = smart_money_index(df)
    recent = df.tail(20)
    return {
        "net_delta": float(recent["delta"].sum()),
        "cumulative_delta": float(df["cumulative_delta"].iloc[-1]),
        "buy_pressure": float(recent["buy_pressure"].mean()),
        "sell_pressure": float(recent["sell_pressure"].mean()),
        "pressure_regime": recent["pressure_regime"].mode().iloc[0] if len(recent) > 0 else "neutral",
        "imbalance_zscore": float(df["delta_zscore"].iloc[-1]) if "delta_zscore" in df.columns else 0,
        "absorption_signals": int(recent["absorption"].sum()) if "absorption" in df.columns else 0,
        "distribution_signals": int(recent["distribution"].sum()) if "distribution" in df.columns else 0,
        "smart_money_regime": recent["sm_regime"].mode().iloc[0] if len(recent) > 0 else "neutral",
        "sm_index": float(df["sm_index"].iloc[-1]) if "sm_index" in df.columns else 0.5,
        "delta_divergence": _check_delta_divergence(df),
    }


def _check_delta_divergence(df: pd.DataFrame) -> str:
    if len(df) < 5 or "cumulative_delta" not in df.columns:
        return "none"
    recent_close = df["close"].tail(5)
    recent_delta = df["cumulative_delta"].tail(5)
    price_rising = recent_close.iloc[-1] > recent_close.iloc[0]
    delta_rising = recent_delta.iloc[-1] > recent_delta.iloc[0]
    if price_rising and not delta_rising:
        return "bearish_divergence"
    if not price_rising and delta_rising:
        return "bullish_divergence"
    return "no_divergence"