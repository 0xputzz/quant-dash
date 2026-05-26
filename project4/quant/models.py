import pandas as pd
import numpy as np
from quant.indicators import (
    add_vwap, mean_reversion_signal, momentum_signal,
    volatility_breakout, trend_following, add_adx,
    add_atr, rsi, macd, bollinger_bands,
    regime_detection, kalman_filter_estimate, volume_profile_analysis
)
from quant.risk import sharpe_ratio, max_drawdown, var_historical, kelly_criterion
from typing import Dict, Optional


def run_full_analysis(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_vwap(df)
    df = add_atr(df)
    df = add_adx(df)
    df = rsi(df)
    df = macd(df)
    df = bollinger_bands(df)
    df = mean_reversion_signal(df)
    df = momentum_signal(df)
    df = volatility_breakout(df)
    df = trend_following(df)
    df = regime_detection(df)
    df = volume_profile_analysis(df)
    if len(df) > 2:
        df["kalman_estimate"] = kalman_filter_estimate(df["close"])
        df["kalman_residual"] = df["close"] - df["kalman_estimate"]
    df["sma_20"] = df["close"].rolling(20).mean()
    df["sma_50"] = df["close"].rolling(50).mean()
    df["sma_200"] = df["close"].rolling(200).mean()
    df["ema_9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
    return df


def generate_quant_summary(df: pd.DataFrame, info: dict = None) -> Dict:
    if df.empty or len(df) < 10:
        return {}
    close = df["close"]
    returns = close.pct_change().dropna()
    last_close = float(close.iloc[-1])
    summary = {
        "price": last_close,
        "change_pct": float(close.pct_change().iloc[-1]) if len(close) > 1 else 0,
        "volume": int(df["volume"].iloc[-1]) if "volume" in df.columns else 0,
        "vwap": float(df["vwap"].iloc[-1]) if "vwap" in df.columns else last_close,
        "atr": float(df["atr"].iloc[-1]) if "atr" in df.columns else 0,
        "atr_pct": float(df["atr_pct"].iloc[-1]) if "atr_pct" in df.columns else 0,
        "rsi": float(df["rsi"].iloc[-1]) if "rsi" in df.columns else 50,
        "adx": float(df["adx"].iloc[-1]) if "adx" in df.columns else 0,
        "macd": float(df["macd"].iloc[-1]) if "macd" in df.columns else 0,
        "macd_signal": float(df["macd_signal"].iloc[-1]) if "macd_signal" in df.columns else 0,
        "trend_strength": float(df["trend_strength"].iloc[-1]) if "trend_strength" in df.columns else 0,
        "regime": df["regime"].iloc[-1] if "regime" in df.columns else "unknown",
        "zscore": float(df["z_score"].iloc[-1]) if "z_score" in df.columns else 0,
        "vol_breakout_score": float(df["vol_breakout_score"].iloc[-1]) if "vol_breakout_score" in df.columns else 50,
        "bb_position": float(df["bb_position"].iloc[-1]) if "bb_position" in df.columns else 0.5,
        "vp_poc": float(df["vp_poc"].iloc[-1]) if "vp_poc" in df.columns else last_close,
        "volatility": float(returns.std()) if len(returns) > 0 else 0,
    }
    if len(returns) > 20:
        sharpe_data = sharpe_ratio(returns)
        summary["sharpe"] = sharpe_data.get("sharpe_ratio", 0)
        summary["annual_vol"] = sharpe_data.get("annualized_volatility", 0)
        summary["var_95"] = var_historical(returns, 0.95)
        summary["win_rate"] = sharpe_data.get("win_rate", 0)
        dd_info = max_drawdown((1 + returns).cumprod())
        summary["max_drawdown"] = dd_info.get("max_drawdown", 0)
    if info:
        summary.update({k: v for k, v in info.items() if v is not None})
    return summary


def generate_composite_score(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty or len(df) < 10:
        return {"bull_score": 50, "bear_score": 50, "net_score": 0, "confidence": 0}
    scores = {}
    # RSI: 0-100, oversold=30 (bullish), overbought=70 (bearish)
    rsi_val = float(df["rsi"].iloc[-1]) if "rsi" in df.columns else 50
    scores["rsi_bull"] = max(0, min(100, (50 - rsi_val) * 2 + 50))
    # MACD: above signal = bull
    if "macd" in df.columns and "macd_signal" in df.columns:
        macd_bull = 1 if df["macd"].iloc[-1] > df["macd_signal"].iloc[-1] else 0
        scores["macd_bull"] = macd_bull * 100
    else:
        scores["macd_bull"] = 50
    # Trend: sma_20 > sma_50
    if "sma_20" in df.columns and "sma_50" in df.columns:
        trend_bull = 1 if df["sma_20"].iloc[-1] > df["sma_50"].iloc[-1] else 0
        scores["trend_bull"] = trend_bull * 100
    else:
        scores["trend_bull"] = 50
    # VWAP: close > VWAP
    if "vwap" in df.columns:
        vwap_bull = 1 if df["close"].iloc[-1] > df["vwap"].iloc[-1] else 0
        scores["vwap_bull"] = vwap_bull * 100
    else:
        scores["vwap_bull"] = 50
    # Momentum
    if "roc" in df.columns:
        roc_bull = 1 if df["roc"].iloc[-1] > 0 else 0
        scores["momentum_bull"] = roc_bull * 100
    else:
        scores["momentum_bull"] = 50
    # BB position
    if "bb_position" in df.columns:
        bb_pos = df["bb_position"].iloc[-1]
        scores["bb_bull"] = 100 - (bb_pos * 100)
    else:
        scores["bb_bull"] = 50
    # Mean reversion zscore
    if "z_score" in df.columns:
        z = df["z_score"].iloc[-1]
        scores["mr_bull"] = max(0, min(100, 50 - (z / 4) * 100))
    else:
        scores["mr_bull"] = 50
    # Volume breakout
    if "vol_breakout_score" in df.columns:
        scores["breakout_bull"] = df["vol_breakout_score"].iloc[-1]
    else:
        scores["breakout_bull"] = 50
    # Volume
    if "volume" in df.columns and len(df["volume"]) > 20:
        vol_ratio = df["volume"].iloc[-1] / df["volume"].rolling(20).mean().iloc[-1]
        scores["volume_bull"] = min(100, vol_ratio * 50)
    else:
        scores["volume_bull"] = 50
    # ADX trend
    if "adx" in df.columns:
        adx_val = df["adx"].iloc[-1]
        scores["adx_bull"] = min(100, adx_val * 2) if df["plus_di"].iloc[-1] > df["minus_di"].iloc[-1] else max(0, 100 - adx_val * 2)
    else:
        scores["adx_bull"] = 50
    weights = {
        "rsi_bull": 0.12, "macd_bull": 0.12, "trend_bull": 0.12,
        "vwap_bull": 0.10, "momentum_bull": 0.10, "bb_bull": 0.08,
        "mr_bull": 0.08, "breakout_bull": 0.10, "volume_bull": 0.08,
        "adx_bull": 0.10,
    }
    bull_score = sum(scores.get(k, 50) * v for k, v in weights.items())
    std_scores = np.std([scores.get(k, 50) for k in weights.keys()])
    confidence = max(0, min(100, 100 - std_scores * 2))
    return {
        "bull_score": round(bull_score, 1),
        "bear_score": round(100 - bull_score, 1),
        "net_score": round(bull_score - 50, 1),
        "confidence": round(confidence, 1),
        "details": {k: round(v, 1) for k, v in scores.items()},
    }


def backtest_simple_strategy(df: pd.DataFrame, entry_rule: str = "trend") -> pd.DataFrame:
    df = df.copy()
    returns = df["close"].pct_change()
    if entry_rule == "trend":
        signal = np.where(df["sma_20"] > df["sma_50"], 1, 0)
    elif entry_rule == "mean_reversion":
        signal = np.where(df["z_score"] < -2, 1, np.where(df["z_score"] > 2, -1, 0))
    elif entry_rule == "momentum":
        signal = np.where(df["roc"] > 0.01, 1, np.where(df["roc"] < -0.01, -1, 0))
    elif entry_rule == "breakout":
        signal = np.where(df["vol_breakout_up"], 1, np.where(df["vol_breakout_down"], -1, 0))
    else:
        signal = np.zeros(len(df))
    df["strategy_returns"] = returns * pd.Series(signal, index=df.index).shift(1)
    df["equity_curve"] = (1 + df["strategy_returns"].fillna(0)).cumprod()
    return df