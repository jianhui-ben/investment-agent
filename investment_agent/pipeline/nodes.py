"""Pipeline nodes. All math lives here in plain Python — the LLM (Phase 2)
only ever consumes QuantNode's pre-computed metrics, never computes its own.

Execution isolation contract (enforced in ExecutionNode):
1. Input type: only a TradeOrder dataclass — no strings, no dicts.
2. Phase 1 supports sandbox mode only: append to the audit log, do nothing else.
3. Broker write access (Phase 4) will be imported only in this node's module.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from investment_agent.config import RiskConfig
from investment_agent.data.feed import DataFeed
from investment_agent.models import ExecutionMode, Fundamentals, QuantMetrics, TradeOrder

logger = logging.getLogger(__name__)

_DEFAULT_HORIZONS = (5, 20, 60)
_DEFAULT_WEIGHTS = {5: 0.2, 20: 0.5, 60: 0.3}
_MOMENTUM_STEEPNESS = 10.0  # logistic squash: ±10% blended return ≈ 0.73 / 0.27


class DataFetcher:
    """Pulls a warmed-up history window and fundamentals from the feed."""

    def __init__(self, feed: DataFeed, warmup_days: int = 90):
        self.feed = feed
        self.warmup_days = warmup_days

    def fetch(self, ticker: str, as_of: date) -> tuple[pd.DataFrame, Fundamentals]:
        # 2x calendar buffer so warmup_days of *trading* days are available.
        start = as_of - timedelta(days=self.warmup_days * 2)
        history = self.feed.get_price_history(ticker, start, as_of)
        return history, self.feed.get_fundamentals(ticker)


class QuantNode:
    """Deterministic metrics from price history. Never an LLM."""

    def __init__(self, horizons: tuple[int, ...] = _DEFAULT_HORIZONS):
        self.horizons = horizons

    def compute(self, history: pd.DataFrame, fundamentals: Fundamentals) -> QuantMetrics:
        closes = history["close"]
        if len(closes) <= max(self.horizons):
            raise ValueError(
                f"insufficient history: {len(closes)} rows for horizons {self.horizons}"
            )

        returns = {
            f"{h}d": float(closes.iloc[-1] / closes.iloc[-1 - h] - 1) for h in self.horizons
        }
        drawdown = float((closes / closes.cummax() - 1).min())

        weights = (
            _DEFAULT_WEIGHTS
            if set(self.horizons) == set(_DEFAULT_WEIGHTS)
            else {h: 1 / len(self.horizons) for h in self.horizons}
        )
        blend = sum(weights[h] * returns[f"{h}d"] for h in self.horizons)
        momentum_score = 1.0 / (1.0 + math.exp(-_MOMENTUM_STEEPNESS * blend))

        return QuantMetrics(
            ticker=fundamentals.ticker,
            as_of=closes.index[-1].date(),
            close=float(closes.iloc[-1]),
            returns=returns,
            momentum_score=momentum_score,
            max_drawdown=drawdown,
            fundamentals=fundamentals,
        )


class RiskFilter:
    """Hard Python rules. Phase 1: max position size; sector concentration and
    daily loss limits land in Phase 3 with portfolio state."""

    def __init__(self, risk: RiskConfig):
        self.risk = risk

    def apply(self, order: TradeOrder) -> TradeOrder | None:
        max_value = self.risk.portfolio_value_usd * self.risk.max_position_size_pct
        if order.est_value <= max_value:
            return order
        clipped_quantity = int(max_value // order.est_price)
        if clipped_quantity <= 0:
            logger.warning(
                "risk filter rejected %s %s: single share exceeds position cap $%.2f",
                order.action.value, order.ticker, max_value,
            )
            return None
        logger.info(
            "risk filter clipped %s %s from %d to %d shares (cap $%.2f)",
            order.action.value, order.ticker, order.quantity, clipped_quantity, max_value,
        )
        return replace(order, quantity=clipped_quantity)


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    mode: ExecutionMode
    order: TradeOrder
    timestamp: str


class ExecutionNode:
    def __init__(self, mode: ExecutionMode, audit_log_path: Path):
        self.mode = mode
        self.audit_log_path = Path(audit_log_path)

    def execute(self, order: TradeOrder) -> ExecutionResult:
        if not isinstance(order, TradeOrder):
            raise TypeError(
                f"ExecutionNode accepts only TradeOrder, got {type(order).__name__}"
            )
        if self.mode is not ExecutionMode.SANDBOX:
            raise NotImplementedError(
                f"{self.mode.value} execution lands in a later phase; Phase 1 is sandbox-only"
            )

        timestamp = datetime.now(timezone.utc).isoformat()
        result = ExecutionResult(
            status="would_execute", mode=self.mode, order=order, timestamp=timestamp
        )
        self._audit(result)
        logger.info(
            "SANDBOX: WOULD EXECUTE %s %d %s @ ~$%.2f (strategy=%s)",
            order.action.value.upper(), order.quantity, order.ticker,
            order.est_price, order.strategy,
        )
        return result

    def _audit(self, result: ExecutionResult) -> None:
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        order = result.order
        entry = {
            "ts": result.timestamp,
            "mode": result.mode.value,
            "status": result.status,
            "ticker": order.ticker,
            "action": order.action.value,
            "quantity": order.quantity,
            "est_price": order.est_price,
            "est_value": order.est_value,
            "strategy": order.strategy,
            "as_of": order.as_of.isoformat(),
        }
        with self.audit_log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
