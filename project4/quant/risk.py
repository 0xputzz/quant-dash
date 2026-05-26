import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from scipy.stats import norm


def sharpe_ratio(returns: pd.Series, rf: float = 0.04) -> Dict:
    clean = returns.dropna()
    if len(clean) < 2:
        return {}
    excess = clean - rf / 252
    sr = float(excess.mean() / excess.std() * np.sqrt(252)) if excess.std() > 0 else 0.0
    return {
        "sharpe_ratio": sr,
        "annualized_return": float(clean.mean() * 252),
        "annualized_volatility": float(clean.std() * np.sqrt(252)),
        "positive_days_pct": float((clean > 0).mean()),
        "avg_win": float(clean[clean > 0].mean()) if (clean > 0).any() else 0,
        "avg_loss": float(clean[clean < 0].mean()) if (clean < 0).any() else 0,
        "win_rate": float((clean > 0).mean()),
        "profit_factor": abs(float(clean[clean > 0].sum() / clean[clean < 0].sum())) if (clean < 0).any() else float("inf"),
    }


def sortino_ratio(returns: pd.Series, rf: float = 0.04, target: float = 0.0) -> float:
    clean = returns.dropna()
    excess = clean - rf / 252
    downside = clean[clean < target] - target
    if len(downside) < 2:
        return 0.0
    downside_std = np.sqrt(np.mean(downside ** 2))
    return float(excess.mean() * np.sqrt(252) / downside_std) if downside_std > 0 else 0.0


def calmar_ratio(cumulative: pd.Series, window: int = 252) -> float:
    returns = cumulative.pct_change().dropna()
    if len(returns) < window:
        return 0.0
    annual_return = returns.mean() * 252
    rolling_max = cumulative.rolling(window).max()
    drawdown = (cumulative - rolling_max) / rolling_max
    max_dd = abs(drawdown.min())
    return annual_return / max_dd if max_dd > 0 else 0.0


def var_historical(returns: pd.Series, confidence: float = 0.95) -> float:
    return float(np.percentile(returns.dropna(), (1 - confidence) * 100))


def var_parametric(returns: pd.Series, confidence: float = 0.95) -> float:
    clean = returns.dropna()
    mu = clean.mean()
    sigma = clean.std()
    return mu + sigma * norm.ppf(1 - confidence)


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    var_val = var_historical(returns, confidence)
    clean = returns.dropna()
    return float(clean[clean <= var_val].mean())


def max_drawdown(cumulative: pd.Series) -> Dict:
    rolling_max = cumulative.expanding().min()  # trick: store as negative
    # Actually use proper expanding max
    rolling_max = cumulative.expanding().max()
    drawdown_series = (cumulative - rolling_max) / rolling_max
    max_dd = drawdown_series.min()
    end = drawdown_series.idxmin()
    peak = cumulative[:end].idxmax() if pd.notna(end) else None
    return {
        "max_drawdown": float(max_dd),
        "peak": str(peak) if peak else None,
        "trough": str(end) if end else None,
        "current_drawdown": float(drawdown_series.iloc[-1]),
    }


def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float, fraction: float = 0.25) -> Dict:
    abs_loss = abs(avg_loss) if avg_loss != 0 else 1e-10
    b = avg_win / abs_loss if abs_loss != 0 else 0
    p = win_rate
    q = 1 - p
    full_kelly = p - (q / b) if b != 0 else 0
    half_kelly = full_kelly * 0.5
    quarter_kelly = full_kelly * fraction
    optimal_f = max(0.0, min(full_kelly, 0.5))
    return {
        "full_kelly": max(0.0, full_kelly),
        "half_kelly": max(0.0, half_kelly),
        "quarter_kelly": max(0.0, quarter_kelly),
        "recommended_stake": max(0.005, optimal_f),
        "win_rate": win_rate,
        "avg_win_loss_ratio": b,
    }


def risk_of_ruin(win_rate: float, risk_per_trade: float, edge: float = 0.01) -> float:
    if win_rate >= 1.0 or risk_per_trade <= 0:
        return 0.0
    p = win_rate
    q = 1 - p
    if p == q:
        return 1.0
    if p == 0:
        return 1.0
    ror = ((1 - edge) / (1 + edge)) ** (1 / risk_per_trade)
    return float(ror)


def value_at_risk_decomposition(returns: pd.Series) -> Dict:
    clean = returns.dropna()
    return {
        "var_95_hist": var_historical(clean, 0.95),
        "var_99_hist": var_historical(clean, 0.99),
        "var_95_param": var_parametric(clean, 0.95),
        "var_99_param": var_parametric(clean, 0.99),
        "cvar_95": cvar(clean, 0.95),
        "cvar_99": cvar(clean, 0.99),
        "max_drawdown": float((clean.cumsum() / clean.cumsum().expanding().max() - 1).min()),
    }


def estimate_position_size(
    capital: float, price: float, volatility: float,
    max_risk_pct: float = 0.02, stop_loss_pct: float = 0.02
) -> Dict:
    max_risk_amount = capital * max_risk_pct
    risk_per_share = price * stop_loss_pct if stop_loss_pct > 0 else price * volatility
    position_size = int(max_risk_amount / risk_per_share) if risk_per_share > 0 else 0
    position_value = position_size * price
    return {
        "position_size_shares": position_size,
        "position_value": position_value,
        "position_pct": position_value / capital if capital > 0 else 0,
        "max_risk_amount": max_risk_amount,
        "risk_per_share": risk_per_share,
    }


def performance_summary(equity_curve: pd.Series) -> Dict:
    returns = equity_curve.pct_change().dropna()
    if len(returns) < 2:
        return {}
    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)
    sharpe = sharpe_ratio(returns).get("sharpe_ratio", 0)
    dd_info = max_drawdown(equity_curve)
    return {
        "total_return": total_return,
        "annualized_return": float(returns.mean() * 252),
        "annualized_vol": float(returns.std() * np.sqrt(252)),
        "sharpe": sharpe,
        "sortino": sortino_ratio(returns),
        "calmar": calmar_ratio(equity_curve),
        "max_drawdown": dd_info["max_drawdown"],
        "win_rate": float((returns > 0).mean()),
        "avg_daily_return": float(returns.mean()),
        "total_trades": len(returns),
    }