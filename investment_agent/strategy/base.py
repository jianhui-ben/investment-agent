"""Adding a new strategy = one subclass here + one config entry in strategies.yaml."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping

from investment_agent.models import QuantMetrics, StrategySignal


class Strategy(ABC):
    name: str

    def __init__(self, params: Mapping[str, Any]):
        self.params = params

    @abstractmethod
    def generate_signal(self, metrics: QuantMetrics) -> StrategySignal: ...
