import json
from datetime import date
from pathlib import Path

import pandas as pd

from investment_agent.config import (
    Config,
    LLMConfig,
    RiskConfig,
    SystemConfig,
    StrategyConfig,
)
from investment_agent.models import Action, ExecutionMode, Fundamentals
from investment_agent.pipeline.run import run_once


class StubFeed:
    """Deterministic DataFeed for driving the pipeline to a known outcome."""

    def __init__(self, closes: list[float], fundamentals: Fundamentals):
        index = pd.bdate_range(end="2024-06-28", periods=len(closes), name="date")
        self.frame = pd.DataFrame({"close": closes}, index=index)
        self.fundamentals = fundamentals

    def get_price_history(self, ticker, start, end):
        return self.frame.loc[pd.Timestamp(start) : pd.Timestamp(end)]

    def get_fundamentals(self, ticker):
        return self.fundamentals


def make_config(tmp_path: Path) -> Config:
    return Config(
        system=SystemConfig(
            execution_mode=ExecutionMode.SANDBOX,
            require_human_approval=True,
            audit_log_path=tmp_path / "logs" / "trades.jsonl",
        ),
        active_strategies=(
            StrategyConfig(name="value", weight=0.5, params={"pe_max": 20, "pb_max": 2.0, "min_market_cap_b": 5}),
            StrategyConfig(name="momentum", weight=0.5, params={"lookback_days": 20, "min_momentum_score": 0.6}),
        ),
        risk=RiskConfig(
            max_position_size_pct=0.05,
            max_sector_concentration_pct=0.30,
            daily_loss_limit_pct=0.02,
            portfolio_value_usd=100_000,
        ),
        llm=LLMConfig(
            enabled=False,
            model="claude-sonnet-5",
            analysis_node_max_tokens=2048,
            trace_path=tmp_path / "logs" / "llm_trace.jsonl",
        ),
        raw={},
    )


def rising_feed() -> StubFeed:
    closes = [100.0 * 1.002**i for i in range(130)]
    return StubFeed(
        closes, Fundamentals(ticker="TEST", pe=10.0, pb=1.0, market_cap_b=50.0, sector="Technology")
    )


def flat_expensive_feed() -> StubFeed:
    return StubFeed(
        [100.0] * 130,
        Fundamentals(ticker="TEST", pe=55.0, pb=8.0, market_cap_b=50.0, sector="Technology"),
    )


class StubAnalysisNode:
    """Implements AnalysisNode's interface; marks each signal it touches."""

    def __init__(self):
        self.analyzed = []

    def analyze(self, signal):
        from dataclasses import replace

        self.analyzed.append(signal.ticker)
        return replace(signal, qualitative_notes="stub analysis", confidence=0.5)


def enable_llm(config: Config) -> Config:
    from dataclasses import replace

    return replace(config, llm=replace(config.llm, enabled=True))


class TestAnalysisWiring:
    def test_enabled_llm_enriches_every_signal(self, tmp_path):
        config = enable_llm(make_config(tmp_path))
        node = StubAnalysisNode()
        report = run_once(
            config, ["TEST"], feed=rising_feed(), as_of=date(2024, 6, 28),
            analysis_node=node,
        )
        assert len(node.analyzed) == 2  # one per strategy signal
        assert all(s.confidence == 0.5 for s in report.signals)
        assert all(s.qualitative_notes == "stub analysis" for s in report.signals)

    def test_disabled_llm_skips_analysis(self, tmp_path):
        config = make_config(tmp_path)  # llm.enabled is False
        node = StubAnalysisNode()
        report = run_once(
            config, ["TEST"], feed=rising_feed(), as_of=date(2024, 6, 28),
            analysis_node=node,
        )
        assert node.analyzed == []
        assert all(s.confidence is None for s in report.signals)


class TestRunOnce:
    def test_buy_signal_flows_to_sandbox_audit_log(self, tmp_path):
        config = make_config(tmp_path)
        feed = rising_feed()
        report = run_once(config, ["TEST"], feed=feed, as_of=date(2024, 6, 28))

        assert len(report.signals) == 2  # one per active strategy
        assert report.order is not None
        assert report.order.action is Action.BUY
        last_close = feed.frame["close"].iloc[-1]
        assert report.order.quantity == int(5000 // last_close)  # 5% of $100k cap
        assert report.execution.status == "would_execute"

        lines = (tmp_path / "logs" / "trades.jsonl").read_text().strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["status"] == "would_execute"

    def test_no_buy_signal_means_no_order_and_no_audit_entry(self, tmp_path):
        config = make_config(tmp_path)
        report = run_once(
            config, ["TEST"], feed=flat_expensive_feed(), as_of=date(2024, 6, 28)
        )
        assert len(report.signals) == 2
        assert all(s.action is Action.HOLD for s in report.signals)
        assert report.order is None
        assert report.execution is None
        assert not (tmp_path / "logs" / "trades.jsonl").exists()
