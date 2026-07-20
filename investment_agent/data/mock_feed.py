"""Local data feed: reads the cache seeded by scripts/seed_cache.py when present,
otherwise generates deterministic synthetic data. Never touches the network."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from investment_agent.models import Fundamentals

# Synthetic series are generated once over this fixed range and sliced per
# request, so overlapping windows are always consistent.
_FULL_RANGE = ("2020-01-01", "2026-12-31")

_SECTORS = ("Technology", "Healthcare", "Financials", "Energy", "Consumer", "Industrials")


def _ticker_hash(ticker: str) -> int:
    return int.from_bytes(hashlib.sha256(ticker.encode()).digest()[:8], "big")


class MockDataFeed:
    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._synthetic_prices: dict[str, pd.DataFrame] = {}

    def get_price_history(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        full = self._load_prices(ticker)
        return full.loc[pd.Timestamp(start) : pd.Timestamp(end)]

    def get_fundamentals(self, ticker: str) -> Fundamentals:
        if self.cache_dir:
            path = self.cache_dir / f"{ticker}_fundamentals.json"
            if path.exists():
                data = json.loads(path.read_text())
                return Fundamentals(ticker=ticker, **data)
        return self._synthetic_fundamentals(ticker)

    def _load_prices(self, ticker: str) -> pd.DataFrame:
        if self.cache_dir:
            path = self.cache_dir / f"{ticker}.csv"
            if path.exists():
                frame = pd.read_csv(path, index_col=0, parse_dates=True)
                frame.index.name = "date"
                return frame[["open", "high", "low", "close", "volume"]]
        if ticker not in self._synthetic_prices:
            self._synthetic_prices[ticker] = self._generate_prices(ticker)
        return self._synthetic_prices[ticker]

    def _generate_prices(self, ticker: str) -> pd.DataFrame:
        h = _ticker_hash(ticker)
        rng = np.random.default_rng(h % 2**32)
        index = pd.bdate_range(*_FULL_RANGE, name="date")
        # Per-ticker drift in [-0.001, +0.001] daily; ~2% daily vol.
        drift = ((h >> 16) % 21 - 10) / 1e4
        log_returns = rng.normal(loc=drift, scale=0.02, size=len(index))
        close = 100.0 * np.exp(np.cumsum(log_returns))
        open_ = np.concatenate([[100.0], close[:-1]])
        high = np.maximum(open_, close) * 1.002
        low = np.minimum(open_, close) * 0.998
        volume = rng.integers(1_000_000, 5_000_000, size=len(index))
        return pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
            index=index,
        )

    def _synthetic_fundamentals(self, ticker: str) -> Fundamentals:
        h = _ticker_hash(ticker)
        return Fundamentals(
            ticker=ticker,
            pe=8.0 + h % 35,
            pb=0.8 + ((h >> 4) % 50) / 10,
            market_cap_b=5.0 + (h >> 8) % 995,
            sector=_SECTORS[h % len(_SECTORS)],
        )
