"""One end-to-end pipeline pass: fetch → quant → strategies → top BUY signal →
risk filter → sandbox execution (log-only).

The naive top-signal-to-order conversion here is the Phase 3 SignalAggregator's
placeholder; sizing targets the max-position cap and RiskFilter remains the
enforcement point.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import date

from investment_agent.config import Config, load_config
from investment_agent.data.feed import DataFeed
from investment_agent.data.mock_feed import MockDataFeed
from investment_agent.models import Action, StrategySignal, TradeOrder
from investment_agent.pipeline.analysis_node import AnalysisNode
from investment_agent.pipeline.nodes import (
    DataFetcher,
    ExecutionNode,
    ExecutionResult,
    QuantNode,
    RiskFilter,
)
from investment_agent.strategy import build_strategies

logger = logging.getLogger(__name__)


@dataclass
class PipelineReport:
    signals: list[StrategySignal]
    order: TradeOrder | None
    execution: ExecutionResult | None


def _default_analysis_node(config: Config) -> AnalysisNode:
    import anthropic

    from investment_agent.llm.traced import TracedLLM

    llm = TracedLLM(anthropic.Anthropic(), trace_path=config.llm.trace_path)
    return AnalysisNode(llm, config.llm)


def run_once(
    config: Config,
    tickers: list[str],
    feed: DataFeed | None = None,
    as_of: date | None = None,
    analysis_node: AnalysisNode | None = None,
) -> PipelineReport:
    feed = feed if feed is not None else MockDataFeed(cache_dir="data/cache")
    as_of = as_of or date.today()
    strategies = build_strategies(config.active_strategies)
    fetcher = DataFetcher(feed)
    quant = QuantNode()

    signals: list[StrategySignal] = []
    for ticker in tickers:
        history, fundamentals = fetcher.fetch(ticker, as_of)
        metrics = quant.compute(history, fundamentals)
        signals.extend(s.generate_signal(metrics) for s in strategies)

    if config.llm.enabled:
        node = analysis_node or _default_analysis_node(config)
        signals = [node.analyze(s) for s in signals]

    buys = sorted(
        (s for s in signals if s.action is Action.BUY), key=lambda s: s.score, reverse=True
    )
    if not buys:
        logger.info("no actionable BUY signal; nothing to execute")
        return PipelineReport(signals, None, None)

    top = buys[0]
    max_value = config.risk.portfolio_value_usd * config.risk.max_position_size_pct
    quantity = int(max_value // top.metrics.close)
    if quantity <= 0:
        logger.info("top signal %s unaffordable at position cap", top.ticker)
        return PipelineReport(signals, None, None)

    order = TradeOrder(
        ticker=top.ticker,
        action=Action.BUY,
        quantity=quantity,
        est_price=top.metrics.close,
        strategy=top.strategy,
        as_of=top.as_of,
    )
    order = RiskFilter(config.risk).apply(order)
    if order is None:
        return PipelineReport(signals, None, None)

    execution = ExecutionNode(
        config.system.execution_mode, config.system.audit_log_path
    ).execute(order)
    return PipelineReport(signals, order, execution)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="One sandbox pipeline pass")
    parser.add_argument("--config", default="config/strategies.yaml")
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    report = run_once(config, args.tickers, as_of=args.as_of)

    print(f"\nsignals ({len(report.signals)}):")
    for s in report.signals:
        print(f"  [{s.strategy:>8}] {s.ticker} {s.as_of} {s.action.value.upper():<4} "
              f"score={s.score:.2f}  {s.rationale}")
        if s.confidence is not None:
            print(f"           analysis confidence={s.confidence:.2f}  {s.qualitative_notes}")
    if report.order:
        o = report.order
        print(f"\norder: {o.action.value.upper()} {o.quantity} {o.ticker} @ ~${o.est_price:.2f} "
              f"(${o.est_value:,.0f}, strategy={o.strategy})")
        print(f"execution: {report.execution.status} [{report.execution.mode.value}] "
              f"→ {config.system.audit_log_path}")
    else:
        print("\nno order produced")


if __name__ == "__main__":
    main()
