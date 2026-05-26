import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Signal:
    ticker: str
    signal_type: str  # buy, sell, neutral
    confidence: float  # 0-100
    timestamp: datetime = field(default_factory=datetime.now)
    reasons: List[str] = field(default_factory=list)
    model_scores: Dict[str, float] = field(default_factory=dict)
    risk_level: str = "medium"
    suggested_stop: Optional[float] = None
    suggested_target: Optional[float] = None


def generate_signals(df: pd.DataFrame, ticker: str = "") -> List[Signal]:
    if df.empty or len(df) < 20:
        return []
    signals = []
    close = df["close"]
    last_close = float(close.iloc[-1])
    reasons = []
    model_scores = {}
    bull_votes = 0
    bear_votes = 0
    total_votes = 0
    # Mean Reversion
    if "z_score" in df.columns:
        z = float(df["z_score"].iloc[-1])
        model_scores["mean_reversion"] = z
        if z < -2:
            bull_votes += 1
            reasons.append(f"Oversold (Z={z:.1f})")
        elif z > 2:
            bear_votes += 1
            reasons.append(f"Overbought (Z={z:.1f})")
        total_votes += 1
    # RSI
    if "rsi" in df.columns:
        rsi_val = float(df["rsi"].iloc[-1])
        model_scores["rsi"] = rsi_val
        if rsi_val < 30:
            bull_votes += 1
            reasons.append(f"RSI oversold ({rsi_val:.0f})")
        elif rsi_val > 70:
            bear_votes += 1
            reasons.append(f"RSI overbought ({rsi_val:.0f})")
        total_votes += 1
    # MACD
    if "macd" in df.columns and "macd_signal" in df.columns:
        macd_val = float(df["macd"].iloc[-1])
        macd_sig = float(df["macd_signal"].iloc[-1])
        model_scores["macd_diff"] = macd_val - macd_sig
        if df["macd_cross"].iloc[-1] == 1:
            bull_votes += 1
            reasons.append("MACD bullish cross")
        elif df["macd_cross"].iloc[-1] == -1:
            bear_votes += 1
            reasons.append("MACD bearish cross")
        elif macd_val > macd_sig:
            bull_votes += 0.5
        else:
            bear_votes += 0.5
        total_votes += 1
    # Trend (SMA crossover)
    if "sma_20" in df.columns and "sma_50" in df.columns:
        trend_bull = df["sma_20"].iloc[-1] > df["sma_50"].iloc[-1]
        model_scores["trend"] = 1 if trend_bull else -1
        if trend_bull:
            bull_votes += 1
            reasons.append("SMA20 > SMA50 (uptrend)")
        else:
            bear_votes += 1
            reasons.append("SMA20 < SMA50 (downtrend)")
        total_votes += 1
    # VWAP
    if "vwap" in df.columns:
        vwap_bull = last_close > df["vwap"].iloc[-1]
        model_scores["vwap"] = 1 if vwap_bull else -1
        if vwap_bull:
            bull_votes += 0.5
        else:
            bear_votes += 0.5
        total_votes += 0.5
    # Volume breakout
    if "vb_signal" in df.columns:
        vb = int(df["vb_signal"].iloc[-1])
        model_scores["vol_breakout"] = vb
        if vb == 1:
            bull_votes += 1.5
            reasons.append("Volatility breakout UP")
        elif vb == -1:
            bear_votes += 1.5
            reasons.append("Volatility breakout DOWN")
        total_votes += 1
    # BB
    if "bb_position" in df.columns:
        bb_pos = float(df["bb_position"].iloc[-1])
        model_scores["bb_pos"] = bb_pos
        if bb_pos < 0.1:
            bull_votes += 0.5
            reasons.append("Near lower Bollinger band")
        elif bb_pos > 0.9:
            bear_votes += 0.5
            reasons.append("Near upper Bollinger band")
        total_votes += 0.5
    if total_votes == 0:
        return signals
    bull_ratio = bull_votes / total_votes if total_votes > 0 else 0.5
    signal_type = "buy" if bull_ratio > 0.65 else ("sell" if bull_ratio < 0.35 else "neutral")
    confidence = abs(bull_ratio - 0.5) * 200
    # Risk level
    if "atr" in df.columns:
        atr_val = float(df["atr"].iloc[-1])
        atr_pct = atr_val / last_close if last_close > 0 else 0.01
        if signal_type == "buy":
            suggested_stop = last_close - atr_val * 1.5
            suggested_target = last_close + atr_val * 2.0
        elif signal_type == "sell":
            suggested_stop = last_close + atr_val * 1.5
            suggested_target = last_close - atr_val * 2.0
        else:
            suggested_stop = None
            suggested_target = None
        risk_level = "low" if atr_pct < 0.01 else ("high" if atr_pct > 0.03 else "medium")
    else:
        suggested_stop = None
        suggested_target = None
        risk_level = "medium"
    signals.append(Signal(
        ticker=ticker,
        signal_type=signal_type,
        confidence=round(confidence, 1),
        reasons=reasons,
        model_scores=model_scores,
        risk_level=risk_level,
        suggested_stop=suggested_stop,
        suggested_target=suggested_target,
    ))
    return signals


def rank_signals(signals_list: List[Signal]) -> List[Signal]:
    def score(s: Signal) -> float:
        weights = {"buy": 1.0, "neutral": 0.3, "sell": -1.0}
        return s.confidence * weights.get(s.signal_type, 0)
    return sorted(signals_list, key=score, reverse=True)


def signal_summary(signals: List[Signal]) -> Dict:
    buys = [s for s in signals if s.signal_type == "buy"]
    sells = [s for s in signals if s.signal_type == "sell"]
    neutrals = [s for s in signals if s.signal_type == "neutral"]
    return {
        "total": len(signals),
        "buy_signals": len(buys),
        "sell_signals": len(sells),
        "neutral": len(neutrals),
        "top_buy": buys[0].ticker if buys else None,
        "top_sell": sells[0].ticker if sells else None,
        "avg_confidence": np.mean([s.confidence for s in signals]) if signals else 0,
    }