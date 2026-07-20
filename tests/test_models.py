from datetime import date

import pytest

from investment_agent.models import (
    Action,
    ExecutionMode,
    Fundamentals,
    QuantMetrics,
    StrategySignal,
    TradeOrder,
)


def make_metrics(**overrides) -> QuantMetrics:
    defaults = dict(
        ticker="TEST",
        as_of=date(2024, 6, 3),
        close=100.0,
        returns={"5d": 0.01, "20d": 0.04, "60d": 0.10},
        momentum_score=0.62,
        max_drawdown=-0.08,
        fundamentals=Fundamentals(
            ticker="TEST", pe=15.0, pb=1.5, market_cap_b=50.0, sector="Technology"
        ),
    )
    defaults.update(overrides)
    return QuantMetrics(**defaults)


class TestEnums:
    def test_execution_mode_from_string(self):
        assert ExecutionMode("sandbox") is ExecutionMode.SANDBOX
        assert ExecutionMode("paper") is ExecutionMode.PAPER
        assert ExecutionMode("live") is ExecutionMode.LIVE

    def test_invalid_execution_mode_rejected(self):
        with pytest.raises(ValueError):
            ExecutionMode("yolo")


class TestTradeOrder:
    def make_order(self, **overrides) -> TradeOrder:
        defaults = dict(
            ticker="TEST",
            action=Action.BUY,
            quantity=10,
            est_price=100.0,
            strategy="value",
            as_of=date(2024, 6, 3),
        )
        defaults.update(overrides)
        return TradeOrder(**defaults)

    def test_est_value(self):
        assert self.make_order(quantity=10, est_price=100.0).est_value == 1000.0

    def test_hold_is_not_a_valid_order_action(self):
        with pytest.raises(ValueError):
            self.make_order(action=Action.HOLD)

    def test_non_positive_quantity_rejected(self):
        with pytest.raises(ValueError):
            self.make_order(quantity=0)

    def test_non_positive_price_rejected(self):
        with pytest.raises(ValueError):
            self.make_order(est_price=0.0)


class TestStrategySignal:
    def test_signal_holds_typed_metrics(self):
        metrics = make_metrics()
        signal = StrategySignal(
            strategy="momentum",
            ticker="TEST",
            as_of=date(2024, 6, 3),
            action=Action.BUY,
            score=0.7,
            metrics=metrics,
            rationale="momentum above threshold",
        )
        assert signal.metrics.fundamentals.pe == 15.0
        assert signal.action is Action.BUY

    def test_score_must_be_in_unit_interval(self):
        with pytest.raises(ValueError):
            StrategySignal(
                strategy="momentum",
                ticker="TEST",
                as_of=date(2024, 6, 3),
                action=Action.HOLD,
                score=1.5,
                metrics=make_metrics(),
                rationale="bad score",
            )
