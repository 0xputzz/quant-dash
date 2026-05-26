import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import streamlit as st


@st.cache_data(ttl=10, show_spinner=False)
def fetch_ohlcv(ticker: str, period: str = "5d", interval: str = "5m") -> pd.DataFrame:
    try:
        df = yf.download(
            ticker, period=period, interval=interval,
            progress=False, auto_adjust=True
        )
        if df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        df.columns = [c.lower() for c in df.columns]
        rename_map = {"open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        if "volume" in df.columns:
            df["volume"] = df["volume"].fillna(0).astype(int)
        return df
    except Exception as e:
        st.error(f"Data fetch error for {ticker}: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=30, show_spinner=False)
def fetch_info(ticker: str) -> dict:
    try:
        t = yf.Ticker(ticker)
        info = t.info
        return {
            "name": info.get("shortName", info.get("longName", ticker)),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap", 0),
            "pe_ratio": info.get("trailingPE"),
            "dividend_yield": info.get("dividendYield"),
            "beta": info.get("beta"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            "avg_volume": info.get("averageVolume", 0),
            "bid": info.get("bid"),
            "ask": info.get("ask"),
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", "N/A"),
            "previous_close": info.get("previousClose"),
            "open": info.get("open"),
            "day_high": info.get("dayHigh"),
            "day_low": info.get("dayLow"),
        }
    except Exception:
        return {}


def fetch_multi_ohlcv(tickers: list, period: str = "5d", interval: str = "5m") -> Dict[str, pd.DataFrame]:
    results = {}
    with ThreadPoolExecutor(max_workers=min(len(tickers), 10)) as executor:
        futures = {executor.submit(fetch_ohlcv, t, period, interval): t for t in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                results[ticker] = future.result()
            except Exception:
                results[ticker] = pd.DataFrame()
    return results


def fetch_bulk_info(tickers: list) -> Dict[str, dict]:
    results = {}
    with ThreadPoolExecutor(max_workers=min(len(tickers), 10)) as executor:
        futures = {executor.submit(fetch_info, t): t for t in tickers}
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                results[ticker] = future.result()
            except Exception:
                results[ticker] = {}
    return results


def get_current_price(ticker: str) -> Optional[float]:
    try:
        t = yf.Ticker(ticker)
        data = t.history(period="1d", interval="1m")
        if not data.empty:
            return float(data["Close"].iloc[-1])
        info = t.info
        return info.get("regularMarketPrice") or info.get("previousClose")
    except Exception:
        return None


def get_intraday_change(df: pd.DataFrame) -> Tuple[float, float]:
    if df.empty or len(df) < 2:
        return 0.0, 0.0
    open_price = float(df["open"].iloc[-1]) if "open" in df.columns else float(df["close"].iloc[0])
    close_price = float(df["close"].iloc[-1])
    change = close_price - open_price
    change_pct = change / open_price if open_price != 0 else 0.0
    return change, change_pct


def get_bid_ask_spread(ticker: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    try:
        t = yf.Ticker(ticker)
        info = t.info
        bid = info.get("bid")
        ask = info.get("ask")
        if bid and ask and bid > 0:
            spread = (ask - bid) / bid * 100
            return bid, ask, spread
        return None, None, None
    except Exception:
        return None, None, None