import json
from datetime import date

import pandas as pd

from investment_agent.data.mock_feed import MockDataFeed
from investment_agent.models import Fundamentals

START = date(2023, 1, 1)
END = date(2023, 6, 30)


class TestSyntheticPrices:
    def test_returns_ohlcv_frame_on_business_days(self):
        feed = MockDataFeed()
        prices = feed.get_price_history("NVDA", START, END)
        assert list(prices.columns) == ["open", "high", "low", "close", "volume"]
        assert isinstance(prices.index, pd.DatetimeIndex)
        assert prices.index.min() >= pd.Timestamp(START)
        assert prices.index.max() <= pd.Timestamp(END)
        assert (prices.index.dayofweek < 5).all()
        assert (prices[["open", "high", "low", "close"]] > 0).all().all()

    def test_deterministic_across_instances(self):
        a = MockDataFeed().get_price_history("NVDA", START, END)
        b = MockDataFeed().get_price_history("NVDA", START, END)
        pd.testing.assert_frame_equal(a, b)

    def test_different_tickers_differ(self):
        nvda = MockDataFeed().get_price_history("NVDA", START, END)
        aapl = MockDataFeed().get_price_history("AAPL", START, END)
        assert not nvda["close"].equals(aapl["close"])

    def test_subrange_is_a_slice_of_full_range(self):
        feed = MockDataFeed()
        full = feed.get_price_history("NVDA", START, END)
        sub = feed.get_price_history("NVDA", date(2023, 3, 1), date(2023, 4, 30))
        pd.testing.assert_frame_equal(sub, full.loc["2023-03-01":"2023-04-30"])


class TestSyntheticFundamentals:
    def test_returns_typed_fundamentals(self):
        fundamentals = MockDataFeed().get_fundamentals("NVDA")
        assert isinstance(fundamentals, Fundamentals)
        assert fundamentals.ticker == "NVDA"
        assert fundamentals.pe > 0
        assert fundamentals.pb > 0
        assert fundamentals.market_cap_b > 0
        assert fundamentals.sector

    def test_deterministic_across_instances(self):
        assert MockDataFeed().get_fundamentals("NVDA") == MockDataFeed().get_fundamentals("NVDA")


class TestCachedData:
    """The cache is what scripts/seed_cache.py writes; the feed must prefer it."""

    def make_cache(self, tmp_path):
        index = pd.bdate_range("2023-01-02", "2023-01-13", name="date")
        frame = pd.DataFrame(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": [100 + i for i in range(len(index))],
                "volume": 1_000_000,
            },
            index=index,
        )
        frame.to_csv(tmp_path / "NVDA.csv")
        (tmp_path / "NVDA_fundamentals.json").write_text(
            json.dumps({"pe": 55.0, "pb": 30.0, "market_cap_b": 1500.0, "sector": "Technology"})
        )
        return tmp_path

    def test_prefers_cached_prices(self, tmp_path):
        feed = MockDataFeed(cache_dir=self.make_cache(tmp_path))
        prices = feed.get_price_history("NVDA", date(2023, 1, 1), date(2023, 1, 31))
        assert len(prices) == 10
        assert prices["close"].iloc[0] == 100.0

    def test_prefers_cached_fundamentals(self, tmp_path):
        feed = MockDataFeed(cache_dir=self.make_cache(tmp_path))
        fundamentals = feed.get_fundamentals("NVDA")
        assert fundamentals.pe == 55.0
        assert fundamentals.sector == "Technology"

    def test_falls_back_to_synthetic_for_unseeded_ticker(self, tmp_path):
        feed = MockDataFeed(cache_dir=self.make_cache(tmp_path))
        prices = feed.get_price_history("AAPL", START, END)
        assert len(prices) > 0
