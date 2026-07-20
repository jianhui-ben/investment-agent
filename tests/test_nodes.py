import json
from datetime import date

import pandas as pd
import pytest

from investment_agent.config import RiskConfig
from investment_agent.data.mock_feed import MockDataFeed
from investment_agent.models import Action, ExecutionMode, Fundamentals, TradeOrder
from investment_agent.pipeline.nodes import DataFetcher, ExecutionNode, QuantNode, RiskFilter

FUNDAMENTALS = Fundamentals(
    ticker="TEST", pe=15.0, pb=1.5, market_cap_b=50.0, sector="Technology"
)


def price_frame(closes: list[float]) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=len(closes), name="date")
    return pd.DataFrame({"close": closes}, index=index)


class TestQuantNode:
    def test_flat_series_is_neutral(self):
        metrics = QuantNode(horizons=(2, 4)).compute(
            price_frame([100.0] * 10), FUNDAMENTALS
        )
        assert metrics.returns == {"2d": 0.0, "4d": 0.0}
        assert metrics.momentum_score == pytest.approx(0.5)
        assert metrics.max_drawdown == 0.0
        assert metrics.close == 100.0
        assert metrics.fundamentals is FUNDAMENTALS

    def test_horizon_returns_are_exact(self):
        # closes: 100, 102, 104, 106, 108, 110
        metrics = QuantNode(horizons=(2,)).compute(
            price_frame([100.0, 102.0, 104.0, 106.0, 108.0, 110.0]), FUNDAMENTALS
        )
        assert metrics.returns["2d"] == pytest.approx(110.0 / 106.0 - 1)
        assert metrics.momentum_score > 0.5

    def test_negative_momentum_scores_below_half(self):
        metrics = QuantNode(horizons=(2,)).compute(
            price_frame([110.0, 108.0, 106.0, 104.0, 102.0, 100.0]), FUNDAMENTALS
        )
        assert metrics.momentum_score < 0.5

    def test_max_drawdown_from_peak(self):
        metrics = QuantNode(horizons=(2,)).compute(
            price_frame([100.0, 105.0, 110.0, 104.0, 99.0]), FUNDAMENTALS
        )
        assert metrics.max_drawdown == pytest.approx(99.0 / 110.0 - 1)

    def test_as_of_is_last_trading_day(self):
        metrics = QuantNode(horizons=(2,)).compute(price_frame([100.0] * 5), FUNDAMENTALS)
        assert metrics.as_of == date(2024, 1, 5)

    def test_insufficient_history_rejected(self):
        with pytest.raises(ValueError, match="history"):
            QuantNode(horizons=(5,)).compute(price_frame([100.0] * 4), FUNDAMENTALS)


class TestDataFetcher:
    def test_fetches_history_up_to_as_of_with_fundamentals(self):
        fetcher = DataFetcher(MockDataFeed(), warmup_days=90)
        history, fundamentals = fetcher.fetch("NVDA", as_of=date(2023, 6, 30))
        assert history.index.max() <= pd.Timestamp("2023-06-30")
        assert len(history) >= 61  # enough rows for the default (5, 20, 60) horizons
        assert fundamentals.ticker == "NVDA"


class TestRiskFilter:
    RISK = RiskConfig(
        max_position_size_pct=0.05,
        max_sector_concentration_pct=0.30,
        daily_loss_limit_pct=0.02,
        portfolio_value_usd=100_000,
    )

    def make_order(self, quantity: int, est_price: float = 100.0) -> TradeOrder:
        return TradeOrder(
            ticker="TEST",
            action=Action.BUY,
            quantity=quantity,
            est_price=est_price,
            strategy="value",
            as_of=date(2024, 6, 3),
        )

    def test_order_within_limit_unchanged(self):
        order = self.make_order(quantity=10)  # $1,000 <= $5,000 cap
        assert RiskFilter(self.RISK).apply(order) == order

    def test_oversized_order_clipped_to_max_position(self):
        clipped = RiskFilter(self.RISK).apply(self.make_order(quantity=100))  # $10,000
        assert clipped.quantity == 50  # $5,000 cap / $100
        assert clipped.ticker == "TEST"

    def test_unaffordable_order_rejected(self):
        assert RiskFilter(self.RISK).apply(self.make_order(quantity=1, est_price=6000.0)) is None


class TestExecutionNode:
    def make_order(self) -> TradeOrder:
        return TradeOrder(
            ticker="TEST",
            action=Action.BUY,
            quantity=10,
            est_price=100.0,
            strategy="value",
            as_of=date(2024, 6, 3),
        )

    def test_rejects_untyped_input(self, tmp_path):
        node = ExecutionNode(ExecutionMode.SANDBOX, audit_log_path=tmp_path / "trades.jsonl")
        with pytest.raises(TypeError):
            node.execute({"ticker": "TEST", "action": "buy", "quantity": 10})

    def test_sandbox_logs_would_execute_and_does_nothing_else(self, tmp_path):
        log_path = tmp_path / "logs" / "trades.jsonl"
        node = ExecutionNode(ExecutionMode.SANDBOX, audit_log_path=log_path)
        result = node.execute(self.make_order())

        assert result.status == "would_execute"
        lines = log_path.read_text().strip().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["status"] == "would_execute"
        assert entry["mode"] == "sandbox"
        assert entry["ticker"] == "TEST"
        assert entry["quantity"] == 10
        assert entry["strategy"] == "value"

    def test_paper_and_live_not_available_in_phase_1(self, tmp_path):
        for mode in (ExecutionMode.PAPER, ExecutionMode.LIVE):
            node = ExecutionNode(mode, audit_log_path=tmp_path / "trades.jsonl")
            with pytest.raises(NotImplementedError):
                node.execute(self.make_order())
