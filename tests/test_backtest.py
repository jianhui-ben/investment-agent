from datetime import date

import pytest

from investment_agent.backtest.runner import BacktestRunner
from investment_agent.config import StrategyConfig
from investment_agent.data.mock_feed import MockDataFeed
from investment_agent.models import StrategySignal
from investment_agent.strategy import build_strategies

STRATEGY_CONFIGS = (
    StrategyConfig(name="value", weight=0.5, params={"pe_max": 20, "pb_max": 2.0, "min_market_cap_b": 5}),
    StrategyConfig(name="momentum", weight=0.5, params={"lookback_days": 20, "min_momentum_score": 0.6}),
)


class TestStrategyRegistry:
    def test_builds_strategies_from_config(self):
        strategies = build_strategies(STRATEGY_CONFIGS)
        assert [s.name for s in strategies] == ["value", "momentum"]
        assert strategies[0].params["pe_max"] == 20

    def test_unknown_strategy_rejected(self):
        with pytest.raises(ValueError, match="ghost"):
            build_strategies((StrategyConfig(name="ghost", weight=1.0, params={}),))


class TestBacktestRunner:
    def run_backtest(self):
        runner = BacktestRunner(
            feed=MockDataFeed(), strategies=build_strategies(STRATEGY_CONFIGS)
        )
        return runner.run(["NVDA", "AAPL"], start=date(2023, 1, 1), end=date(2023, 6, 30))

    def test_produces_signals_for_all_strategies_and_tickers(self):
        result = self.run_backtest()
        assert result.signals
        assert all(isinstance(s, StrategySignal) for s in result.signals)
        assert {s.strategy for s in result.signals} == {"value", "momentum"}
        assert {s.ticker for s in result.signals} == {"NVDA", "AAPL"}

    def test_signal_dates_within_backtest_range(self):
        result = self.run_backtest()
        assert all(date(2023, 1, 1) <= s.as_of <= date(2023, 6, 30) for s in result.signals)

    def test_summary_counts_match_signals(self):
        result = self.run_backtest()
        summary = result.summary()
        assert set(summary) == {"value", "momentum"}
        total = sum(count for actions in summary.values() for count in actions.values())
        assert total == len(result.signals)
