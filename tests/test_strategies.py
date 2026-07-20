from datetime import date

import pytest

from investment_agent.models import Action, Fundamentals, QuantMetrics
from investment_agent.strategy.base import Strategy
from investment_agent.strategy.momentum import MomentumStrategy
from investment_agent.strategy.value import ValueStrategy


def make_metrics(
    pe=15.0, pb=1.5, market_cap_b=50.0, momentum_score=0.5, returns=None
) -> QuantMetrics:
    return QuantMetrics(
        ticker="TEST",
        as_of=date(2024, 6, 3),
        close=100.0,
        returns=returns if returns is not None else {"5d": 0.0, "20d": 0.0, "60d": 0.0},
        momentum_score=momentum_score,
        max_drawdown=-0.05,
        fundamentals=Fundamentals(
            ticker="TEST", pe=pe, pb=pb, market_cap_b=market_cap_b, sector="Technology"
        ),
    )


VALUE_PARAMS = {"pe_max": 20, "pb_max": 2.0, "min_market_cap_b": 5}
MOMENTUM_PARAMS = {"lookback_days": 20, "min_momentum_score": 0.6}


class TestStrategyBase:
    def test_is_abstract(self):
        with pytest.raises(TypeError):
            Strategy({})


class TestValueStrategy:
    def test_cheap_stock_is_a_buy_with_cheapness_score(self):
        signal = ValueStrategy(VALUE_PARAMS).generate_signal(make_metrics(pe=10.0, pb=1.0))
        assert signal.strategy == "value"
        assert signal.action is Action.BUY
        # mean of (20-10)/20 and (2-1)/2
        assert signal.score == pytest.approx(0.5)
        assert signal.ticker == "TEST"
        assert signal.as_of == date(2024, 6, 3)
        assert signal.rationale

    def test_expensive_stock_holds(self):
        signal = ValueStrategy(VALUE_PARAMS).generate_signal(make_metrics(pe=55.0))
        assert signal.action is Action.HOLD
        assert signal.score == 0.0

    def test_small_cap_fails_screen(self):
        signal = ValueStrategy(VALUE_PARAMS).generate_signal(make_metrics(market_cap_b=2.0))
        assert signal.action is Action.HOLD

    def test_non_positive_pe_holds(self):
        signal = ValueStrategy(VALUE_PARAMS).generate_signal(make_metrics(pe=-8.0))
        assert signal.action is Action.HOLD


class TestMomentumStrategy:
    def test_strong_momentum_is_a_buy(self):
        metrics = make_metrics(momentum_score=0.7, returns={"20d": 0.06})
        signal = MomentumStrategy(MOMENTUM_PARAMS).generate_signal(metrics)
        assert signal.strategy == "momentum"
        assert signal.action is Action.BUY
        assert signal.score == pytest.approx(0.7)

    def test_weak_momentum_is_a_sell_with_inverted_conviction(self):
        metrics = make_metrics(momentum_score=0.3, returns={"20d": -0.06})
        signal = MomentumStrategy(MOMENTUM_PARAMS).generate_signal(metrics)
        assert signal.action is Action.SELL
        assert signal.score == pytest.approx(0.7)

    def test_neutral_momentum_holds(self):
        metrics = make_metrics(momentum_score=0.5, returns={"20d": 0.0})
        signal = MomentumStrategy(MOMENTUM_PARAMS).generate_signal(metrics)
        assert signal.action is Action.HOLD

    def test_missing_lookback_horizon_rejected(self):
        metrics = make_metrics(momentum_score=0.7, returns={"5d": 0.02})
        with pytest.raises(ValueError, match="20d"):
            MomentumStrategy(MOMENTUM_PARAMS).generate_signal(metrics)
