import time
import threading
from typing import Dict, Callable, Optional
from dataclasses import dataclass, field
from datetime import datetime
import streamlit as st


@dataclass
class TickData:
    ticker: str
    price: float
    volume: int
    timestamp: datetime
    bid: Optional[float] = None
    ask: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "price": self.price,
            "volume": self.volume,
            "timestamp": self.timestamp,
            "bid": self.bid,
            "ask": self.ask,
        }


class RealtimeManager:
    def __init__(self):
        self._tickers: Dict[str, dict] = {}
        self._callbacks: Dict[str, Callable] = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._interval = 2.0  # seconds between polls
        self._lock = threading.Lock()

    def add_ticker(self, ticker: str, callback: Optional[Callable] = None):
        with self._lock:
            self._tickers[ticker] = {"last_price": None, "last_update": None}
            if callback:
                self._callbacks[ticker] = callback

    def remove_ticker(self, ticker: str):
        with self._lock:
            self._tickers.pop(ticker, None)
            self._callbacks.pop(ticker, None)

    def set_tickers(self, tickers: list):
        with self._lock:
            self._tickers = {t: {"last_price": None, "last_update": None} for t in tickers}

    def get_last_price(self, ticker: str) -> Optional[float]:
        with self._lock:
            entry = self._tickers.get(ticker, {})
            return entry.get("last_price")

    def get_all_prices(self) -> Dict[str, Optional[float]]:
        with self._lock:
            return {t: v["last_price"] for t, v in self._tickers.items()}

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _poll_loop(self):
        from data.fetcher import get_current_price

        while self._running:
            tickers_snapshot = list(self._tickers.keys())
            for ticker in tickers_snapshot:
                try:
                    price = get_current_price(ticker)
                    if price is not None:
                        with self._lock:
                            if ticker in self._tickers:
                                self._tickers[ticker]["last_price"] = price
                                self._tickers[ticker]["last_update"] = datetime.now()
                        cb = self._callbacks.get(ticker)
                        if cb:
                            try:
                                cb(TickData(
                                    ticker=ticker, price=price, volume=0,
                                    timestamp=datetime.now()
                                ))
                            except Exception:
                                pass
                except Exception:
                    pass
            time.sleep(self._interval)


_g_manager: Optional[RealtimeManager] = None


def get_realtime_manager() -> RealtimeManager:
    global _g_manager
    if _g_manager is None:
        _g_manager = RealtimeManager()
        _g_manager.start()
    return _g_manager