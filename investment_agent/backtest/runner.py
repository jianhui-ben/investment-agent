"""Backtest: replay the signal pipeline over historical windows.

Phase 1 collects StrategySignal outputs only — portfolio simulation and P&L
attribution come later. Fundamentals are point-in-time as of the feed snapshot
(a known Phase 1 simplification).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

from investment_agent.config import load_config
from investment_agent.data.feed import DataFeed
from investment_agent.data.mock_feed import MockDataFeed
from investment_agent.models import StrategySignal
from investment_agent.pipeline.nodes import QuantNode
from investment_agent.strategy import Strategy, build_strategies


@dataclass
class BacktestResult:
    signals: list[StrategySignal]

    def summary(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for signal in self.signals:
            counts[signal.strategy][signal.action.value] += 1
        return {strategy: dict(actions) for strategy, actions in counts.items()}


class BacktestRunner:
    def __init__(
        self,
        feed: DataFeed,
        strategies: list[Strategy],
        quant: QuantNode | None = None,
        warmup_days: int = 90,
        step_days: int = 5,
    ):
        self.feed = feed
        self.strategies = strategies
        self.quant = quant or QuantNode()
        self.warmup_days = warmup_days
        self.step_days = step_days

    def run(self, tickers: list[str], start: date, end: date) -> BacktestResult:
        signals: list[StrategySignal] = []
        min_rows = max(self.quant.horizons) + 1
        for ticker in tickers:
            fundamentals = self.feed.get_fundamentals(ticker)
            history = self.feed.get_price_history(
                ticker, start - timedelta(days=self.warmup_days * 2), end
            )
            eval_dates = history.loc[str(start) : str(end)].index[:: self.step_days]
            for eval_date in eval_dates:
                window = history.loc[:eval_date].tail(self.warmup_days)
                if len(window) < min_rows:
                    continue
                metrics = self.quant.compute(window, fundamentals)
                signals.extend(s.generate_signal(metrics) for s in self.strategies)
        return BacktestResult(signals)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest active strategies over history")
    parser.add_argument("--config", default="config/strategies.yaml")
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--cache-dir", default="data/cache")
    args = parser.parse_args()

    config = load_config(args.config)
    runner = BacktestRunner(
        feed=MockDataFeed(cache_dir=args.cache_dir),
        strategies=build_strategies(config.active_strategies),
        step_days=args.step,
    )
    result = runner.run(args.tickers, args.start, args.end)

    print(f"backtest {args.start} → {args.end}, tickers {args.tickers}")
    print(f"signals collected: {len(result.signals)}")
    for strategy, actions in sorted(result.summary().items()):
        breakdown = ", ".join(f"{action}={count}" for action, count in sorted(actions.items()))
        print(f"  {strategy}: {breakdown}")


if __name__ == "__main__":
    main()
