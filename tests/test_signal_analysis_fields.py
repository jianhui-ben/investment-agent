from datetime import date

import pytest

from investment_agent.models import Action, StrategySignal
from test_models import make_metrics


def make_signal(**overrides) -> StrategySignal:
    defaults = dict(
        strategy="momentum",
        ticker="TEST",
        as_of=date(2024, 6, 3),
        action=Action.BUY,
        score=0.7,
        metrics=make_metrics(),
        rationale="momentum above threshold",
    )
    defaults.update(overrides)
    return StrategySignal(**defaults)


class TestAnalysisFields:
    def test_defaults_mean_analysis_not_run(self):
        signal = make_signal()
        assert signal.qualitative_notes == ""
        assert signal.confidence is None

    def test_analysis_fields_can_be_set(self):
        signal = make_signal(
            qualitative_notes="Bull: strong demand; Bear: valuation stretched",
            confidence=0.65,
        )
        assert "Bull" in signal.qualitative_notes
        assert signal.confidence == 0.65

    def test_confidence_outside_unit_interval_rejected(self):
        with pytest.raises(ValueError):
            make_signal(confidence=1.2)
