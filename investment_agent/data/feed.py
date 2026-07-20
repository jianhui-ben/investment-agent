"""DataFeed interface. Phase 1 ships MockDataFeed; Phase 4 adds a Robinhood
MCP-backed feed implementing the same protocol."""

from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd

from investment_agent.models import Fundamentals


class DataFeed(Protocol):
    def get_price_history(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """OHLCV frame indexed by trading day, inclusive of start/end where data exists."""
        ...

    def get_fundamentals(self, ticker: str) -> Fundamentals: ...
