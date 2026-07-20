from __future__ import annotations

from investment_agent.models import Action, QuantMetrics, StrategySignal
from investment_agent.strategy.base import Strategy


class MomentumStrategy(Strategy):
    """Trades QuantNode's blended momentum score, confirmed by the lookback-horizon return."""

    name = "momentum"

    def generate_signal(self, metrics: QuantMetrics) -> StrategySignal:
        lookback_key = f"{self.params['lookback_days']}d"
        threshold = self.params["min_momentum_score"]
        if lookback_key not in metrics.returns:
            raise ValueError(
                f"QuantNode did not compute the {lookback_key} horizon; "
                f"available: {sorted(metrics.returns)}"
            )

        score = metrics.momentum_score
        lookback_return = metrics.returns[lookback_key]

        if score >= threshold and lookback_return > 0:
            action, conviction = Action.BUY, score
            reason = f"momentum {score:.2f} >= {threshold}, {lookback_key} return {lookback_return:+.1%}"
        elif score <= 1 - threshold and lookback_return < 0:
            action, conviction = Action.SELL, 1 - score
            reason = f"momentum {score:.2f} <= {1 - threshold:.2f}, {lookback_key} return {lookback_return:+.1%}"
        else:
            action, conviction = Action.HOLD, 0.0
            reason = f"momentum {score:.2f} in neutral band"

        return StrategySignal(
            strategy=self.name,
            ticker=metrics.ticker,
            as_of=metrics.as_of,
            action=action,
            score=conviction,
            metrics=metrics,
            rationale=reason,
        )
