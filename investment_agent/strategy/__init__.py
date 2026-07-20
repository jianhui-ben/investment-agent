from __future__ import annotations

from typing import Iterable

from investment_agent.config import StrategyConfig
from investment_agent.strategy.base import Strategy
from investment_agent.strategy.momentum import MomentumStrategy
from investment_agent.strategy.value import ValueStrategy

STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    ValueStrategy.name: ValueStrategy,
    MomentumStrategy.name: MomentumStrategy,
}


def build_strategies(configs: Iterable[StrategyConfig]) -> list[Strategy]:
    strategies = []
    for config in configs:
        cls = STRATEGY_REGISTRY.get(config.name)
        if cls is None:
            raise ValueError(
                f"unknown strategy {config.name!r}; registered: {sorted(STRATEGY_REGISTRY)}"
            )
        strategies.append(cls(config.params))
    return strategies
