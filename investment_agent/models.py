"""Typed structs passed between pipeline nodes.

The execution isolation contract depends on these being real types:
`ExecutionNode` accepts only a `TradeOrder`, never raw strings or dicts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum


class Action(str, Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


class ExecutionMode(str, Enum):
    SANDBOX = "sandbox"
    PAPER = "paper"
    LIVE = "live"


@dataclass(frozen=True)
class Fundamentals:
    ticker: str
    pe: float
    pb: float
    market_cap_b: float
    sector: str


@dataclass(frozen=True)
class QuantMetrics:
    """Deterministic metrics computed by QuantNode — Python math only, never an LLM."""

    ticker: str
    as_of: date
    close: float
    returns: dict[str, float]  # horizon label ("5d", "20d", ...) -> cumulative return
    momentum_score: float  # 0..1
    max_drawdown: float  # <= 0, over the analyzed window
    fundamentals: Fundamentals


@dataclass(frozen=True)
class StrategySignal:
    strategy: str
    ticker: str
    as_of: date
    action: Action
    score: float  # 0..1 conviction
    metrics: QuantMetrics
    rationale: str
    # Set by AnalysisNode (Phase 2); defaults mean LLM analysis has not run.
    qualitative_notes: str = ""
    confidence: float | None = None

    def __post_init__(self):
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0, 1], got {self.score}")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True)
class TradeOrder:
    """The only input type ExecutionNode accepts. BUY/SELL only — HOLD never becomes an order."""

    ticker: str
    action: Action
    quantity: int
    est_price: float
    strategy: str
    as_of: date

    def __post_init__(self):
        if self.action not in (Action.BUY, Action.SELL):
            raise ValueError(f"orders must be BUY or SELL, got {self.action}")
        if self.quantity <= 0:
            raise ValueError(f"quantity must be positive, got {self.quantity}")
        if self.est_price <= 0:
            raise ValueError(f"est_price must be positive, got {self.est_price}")

    @property
    def est_value(self) -> float:
        return self.quantity * self.est_price
