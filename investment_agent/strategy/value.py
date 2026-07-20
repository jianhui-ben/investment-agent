from __future__ import annotations

from investment_agent.models import Action, QuantMetrics, StrategySignal
from investment_agent.strategy.base import Strategy


class ValueStrategy(Strategy):
    """P/E + P/B screener; score is average cheapness relative to the screen caps."""

    name = "value"

    def generate_signal(self, metrics: QuantMetrics) -> StrategySignal:
        f = metrics.fundamentals
        pe_max = self.params["pe_max"]
        pb_max = self.params["pb_max"]
        min_cap = self.params["min_market_cap_b"]

        def hold(reason: str) -> StrategySignal:
            return self._signal(metrics, Action.HOLD, 0.0, reason)

        if f.pe <= 0 or f.pb <= 0:
            return hold(f"non-positive PE ({f.pe}) or PB ({f.pb})")
        if f.market_cap_b < min_cap:
            return hold(f"market cap {f.market_cap_b:.1f}B below {min_cap}B floor")
        if f.pe > pe_max or f.pb > pb_max:
            return hold(f"screen failed: PE {f.pe:.1f} vs {pe_max}, PB {f.pb:.1f} vs {pb_max}")

        cheapness = ((pe_max - f.pe) / pe_max + (pb_max - f.pb) / pb_max) / 2
        score = min(max(cheapness, 0.0), 1.0)
        if score == 0.0:
            return hold(f"at screen boundary: PE {f.pe:.1f}, PB {f.pb:.1f}")
        return self._signal(
            metrics, Action.BUY, score,
            f"screen passed: PE {f.pe:.1f} <= {pe_max}, PB {f.pb:.1f} <= {pb_max}, "
            f"cap {f.market_cap_b:.1f}B; cheapness {score:.2f}",
        )

    def _signal(
        self, metrics: QuantMetrics, action: Action, score: float, rationale: str
    ) -> StrategySignal:
        return StrategySignal(
            strategy=self.name,
            ticker=metrics.ticker,
            as_of=metrics.as_of,
            action=action,
            score=score,
            metrics=metrics,
            rationale=rationale,
        )
