from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ── Asset Presets ──────────────────────────────────────────────
PRESET_ASSETS = {
    "Stocks": {
        "AAPL": "Apple Inc.",
        "MSFT": "Microsoft Corp.",
        "GOOGL": "Alphabet Inc.",
        "AMZN": "Amazon.com Inc.",
        "NVDA": "NVIDIA Corp.",
        "META": "Meta Platforms Inc.",
        "TSLA": "Tesla Inc.",
        "JPM": "JPMorgan Chase & Co.",
        "V": "Visa Inc.",
        "WMT": "Walmart Inc.",
        "JNJ": "Johnson & Johnson",
        "MA": "Mastercard Inc.",
        "PG": "Procter & Gamble",
        "XOM": "Exxon Mobil Corp.",
        "BAC": "Bank of America",
        "DIS": "Walt Disney Co.",
        "NFLX": "Netflix Inc.",
        "ADBE": "Adobe Inc.",
        "CRM": "Salesforce Inc.",
        "AMD": "Advanced Micro Devices",
    },
    "Crypto": {
        "BTC-USD": "Bitcoin USD",
        "ETH-USD": "Ethereum USD",
        "SOL-USD": "Solana USD",
        "DOGE-USD": "Dogecoin USD",
        "XRP-USD": "Ripple USD",
        "ADA-USD": "Cardano USD",
        "AVAX-USD": "Avalanche USD",
        "DOT-USD": "Polkadot USD",
        "MATIC-USD": "Polygon USD",
        "LINK-USD": "Chainlink USD",
    },
    "Forex": {
        "EURUSD=X": "EUR/USD",
        "GBPUSD=X": "GBP/USD",
        "USDJPY=X": "USD/JPY",
        "AUDUSD=X": "AUD/USD",
        "USDCAD=X": "USD/CAD",
        "USDCHF=X": "USD/CHF",
        "NZDUSD=X": "NZD/USD",
        "EURGBP=X": "EUR/GBP",
        "EURJPY=X": "EUR/JPY",
        "GBPJPY=X": "GBP/JPY",
    },
    "Indices": {
        "^GSPC": "S&P 500",
        "^DJI": "Dow Jones Industrial",
        "^IXIC": "NASDAQ Composite",
        "^RUT": "Russell 2000",
        "^VIX": "CBOE Volatility Index",
        "^FTSE": "FTSE 100",
        "^N225": "Nikkei 225",
        "^HSI": "Hang Seng Index",
        "^GDAXI": "DAX (Germany)",
        "^FCHI": "CAC 40 (France)",
    },
    "ETFs": {
        "SPY": "SPDR S&P 500 ETF",
        "QQQ": "Invesco QQQ Trust",
        "IWM": "iShares Russell 2000",
        "DIA": "SPDR Dow Jones",
        "XLF": "Financial Select Sector",
        "XLE": "Energy Select Sector",
        "XLK": "Technology Select Sector",
        "GLD": "SPDR Gold Trust",
        "SLV": "iShares Silver Trust",
        "TLT": "iShares 20+ Year Treasury",
        "EEM": "iShares MSCI Emerging Markets",
        "VWO": "Vanguard FTSE Emerging Markets",
        "ARKK": "ARK Innovation ETF",
        "SOXX": "iShares Semiconductor",
        "SMH": "VanEck Semiconductor",
    },
}

# ── Timeframe Maps ─────────────────────────────────────────────
TIMEFRAME_MAP = {
    "1m": ("1m", "1d"),
    "5m": ("5m", "5d"),
    "15m": ("15m", "7d"),
    "30m": ("30m", "15d"),
    "1h": ("1h", "30d"),
    "4h": ("1h", "90d"),
    "1d": ("1d", "1y"),
    "1wk": ("1wk", "2y"),
}

# ── Default Config ─────────────────────────────────────────────
@dataclass
class DashboardConfig:
    theme: str = "dark"
    refresh_rate: int = 5  # seconds
    default_ticker: str = "AAPL"
    default_timeframe: str = "5m"
    default_asset_class: str = "Stocks"
    watchlist: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL", "NVDA"])
    indicators: Dict[str, bool] = field(default_factory=lambda: {
        "sma_20": True,
        "sma_50": False,
        "sma_200": False,
        "ema_9": True,
        "ema_20": True,
        "bollinger": True,
        "vwap": True,
        "rsi": True,
        "macd": True,
        "volume_profile": False,
        "atr": False,
    })
    ai_signals_enabled: bool = True
    orderflow_enabled: bool = True
    risk_metrics_enabled: bool = True

# ── Color Palette (Quant Dark Theme) ───────────────────────────
COLORS = {
    "bg_primary": "#0E1117",
    "bg_secondary": "#161B22",
    "bg_card": "#1C2128",
    "border": "#30363D",
    "text_primary": "#E6EDF3",
    "text_secondary": "#8B949E",
    "accent_green": "#00FF88",
    "accent_red": "#FF4757",
    "accent_blue": "#1E90FF",
    "accent_yellow": "#FFC107",
    "accent_purple": "#A855F7",
    "accent_cyan": "#00D4FF",
    "buy": "#00C853",
    "sell": "#FF1744",
    "neutral": "#FFC107",
}

# ── Quant Model Thresholds ─────────────────────────────────────
QUANT_THRESHOLDS = {
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "zscore_mean_reversion": 2.0,
    "momentum_threshold": 0.02,
    "volatility_breakout_factor": 1.5,
    "kelly_fraction": 0.25,
    "var_confidence": 0.95,
    "correlation_threshold": 0.7,
    "minimum_sharpe": 0.5,
    "max_drawdown_alert": 0.10,
}