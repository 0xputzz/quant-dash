import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class ConfidenceScore:
    technical: float
    quantitative: float
    orderflow: float
    trend_strength: float
    volatility_risk: float
    composite: float
    grade: str


def calculate_confidence(df: pd.DataFrame, orderflow_data: dict = None) -> ConfidenceScore:
    if df.empty or len(df) < 20:
        return ConfidenceScore(0, 0, 0, 0, 0, 0, "F")
    scores = {}
    # Technical score (0-100)
    tech_components = []
    if "rsi" in df.columns:
        rsi_val = float(df["rsi"].iloc[-1])
        tech_components.append(100 - abs(rsi_val - 50) * 2)
    if "macd" in df.columns and "macd_signal" in df.columns:
        macd_diff = float((df["macd"] - df["macd_signal"]).iloc[-1])
        macd_range = (df["macd"] - df["macd_signal"]).abs().max()
        if macd_range > 0:
            tech_components.append((macd_diff / macd_range + 1) * 50)
    if "adx" in df.columns:
        adx_val = float(df["adx"].iloc[-1])
        tech_components.append(min(100, adx_val * 2))
    if "bb_position" in df.columns:
        bb_pos = float(df["bb_position"].iloc[-1])
        tech_components.append(100 - abs(bb_pos - 0.5) * 200)
    technical = float(np.mean(tech_components)) if tech_components else 50.0
    # Quantitative score
    returns = df["close"].pct_change().dropna()
    quant_components = []
    if len(returns) > 20:
        sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0
        quant_components.append(min(100, max(0, (sharpe + 2) * 25)))
        win_rate = (returns > 0).mean() * 100
        quant_components.append(win_rate)
        # Moment consistency
        autocorr = returns.autocorr()
        if pd.notna(autocorr):
            quant_components.append(50 - abs(autocorr) * 50)
    quantitative = float(np.mean(quant_components)) if quant_components else 50.0
    # Order flow score
    orderflow = 50.0
    if orderflow_data:
        of_components = []
        buy_pressure = orderflow_data.get("buy_pressure", 0.5)
        of_components.append(min(100, buy_pressure * 100))
        imbalance = orderflow_data.get("imbalance_zscore", 0)
        of_components.append(min(100, max(0, (imbalance + 5) * 10)))
        sm_index = orderflow_data.get("sm_index", 0.5)
        of_components.append(min(100, sm_index * 100))
        orderflow = float(np.mean(of_components)) if of_components else 50.0
    # Trend strength
    trend_score = 50.0
    if "trend_score" in df.columns:
        trend_score = float(df["trend_score"].iloc[-1])
    elif "adx" in df.columns:
        trend_score = min(100, float(df["adx"].iloc[-1]) * 2)
    # Volatility risk
    vol_risk = 50.0
    if "atr_pct" in df.columns:
        atr_pct = float(df["atr_pct"].iloc[-1])
        vol_risk = min(100, max(0, atr_pct * 200))
    else:
        ret_vol = returns.std() * np.sqrt(252) if len(returns) > 20 else 0
        vol_risk = min(100, ret_vol * 100)
    # Composite
    weights = {"technical": 0.25, "quantitative": 0.20, "orderflow": 0.20,
               "trend": 0.20, "volatility": 0.15}
    composite = (
        technical * weights["technical"] +
        quantitative * weights["quantitative"] +
        orderflow * weights["orderflow"] +
        trend_score * weights["trend"] +
        (100 - vol_risk) * weights["volatility"]
    )
    # Grade
    if composite >= 80:
        grade = "A"
    elif composite >= 65:
        grade = "B"
    elif composite >= 50:
        grade = "C"
    elif composite >= 35:
        grade = "D"
    else:
        grade = "F"
    return ConfidenceScore(
        technical=round(technical, 1),
        quantitative=round(quantitative, 1),
        orderflow=round(orderflow, 1),
        trend_strength=round(trend_score, 1),
        volatility_risk=round(vol_risk, 1),
        composite=round(composite, 1),
        grade=grade,
    )


def trend_strength_score(df: pd.DataFrame) -> Dict:
    if df.empty or len(df) < 20:
        return {"score": 50, "description": "Insufficient data", "direction": "neutral"}
    components = {}
    if "adx" in df.columns:
        adx = float(df["adx"].iloc[-1])
        if adx > 40:
            components["adx"] = "Strong trend"
        elif adx > 25:
            components["adx"] = "Moderate trend"
        else:
            components["adx"] = "Weak/No trend"
    if "sma_20" in df.columns and "sma_50" in df.columns:
        up = df["sma_20"].iloc[-1] > df["sma_50"].iloc[-1]
        components["sma_alignment"] = "Bullish aligned" if up else "Bearish aligned"
    if "close" in df.columns:
        close = float(df["close"].iloc[-1])
        sma20 = float(df["sma_20"].iloc[-1]) if "sma_20" in df.columns else close
        components["price_vs_sma"] = "Above SMA20" if close > sma20 else "Below SMA20"
    if "trend_score" in df.columns:
        ts = float(df["trend_score"].iloc[-1])
    else:
        ts = 50
    direction = "bullish" if ts > 55 else ("bearish" if ts < 45 else "neutral")
    return {"score": round(ts, 1), "description": ", ".join(components.values()), "direction": direction}


def volatility_warning(df: pd.DataFrame) -> Dict:
    returns = df["close"].pct_change().dropna()
    if len(returns) < 20:
        return {"level": "low", "message": "Normal volatility", "score": 50}
    current_vol = returns.tail(20).std()
    historical_vol = returns.expanding().std()
    long_term_vol = historical_vol.iloc[-1] if len(historical_vol) > 0 else current_vol
    vol_ratio = current_vol / long_term_vol if long_term_vol > 0 else 1.0
    if "atr_pct" in df.columns:
        atr_pct = float(df["atr_pct"].iloc[-1])
    else:
        atr_pct = current_vol
    score = min(100, max(0, vol_ratio * 50))
    if vol_ratio > 2.0:
        level = "extreme"
        message = f"EXTREME volatility ({vol_ratio:.1f}x normal). Reduce position size."
    elif vol_ratio > 1.5:
        level = "high"
        message = f"High volatility ({vol_ratio:.1f}x normal). Use wider stops."
    elif vol_ratio > 1.2:
        level = "elevated"
        message = "Above-average volatility."
    elif vol_ratio < 0.5:
        level = "low"
        message = "Low volatility. Potential breakout brewing."
    else:
        level = "normal"
        message = "Normal volatility conditions."
    return {"level": level, "message": message, "vol_ratio": round(vol_ratio, 2), "atr_pct": round(atr_pct * 100, 2) if atr_pct else 0, "score": round(score, 1)}