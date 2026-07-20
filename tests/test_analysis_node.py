import json
import re
from datetime import date
from types import SimpleNamespace

import pytest

from investment_agent.config import LLMConfig
from investment_agent.models import Action, StrategySignal
from investment_agent.pipeline.analysis_node import (
    AnalysisNode,
    build_case_prompt,
    consensus,
    CaseOutput,
)
from test_models import make_metrics

LLM_CONFIG = LLMConfig(
    enabled=True,
    model="claude-sonnet-5",
    analysis_node_max_tokens=2048,
    trace_path="unused",
)

# Digits joined by an arithmetic operator (e.g. "104/5", "3*7", "2+2").
# Note "-" is excluded: it appears legitimately in ISO dates and negative values.
ARITHMETIC_PATTERN = re.compile(r"\d\s*[+*/^=]\s*\d")


def text_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        model="claude-sonnet-5",
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text=json.dumps(payload))],
        usage=SimpleNamespace(input_tokens=100, output_tokens=50),
    )


def tool_use_response(name: str, tool_input: dict, tool_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        model="claude-sonnet-5",
        stop_reason="tool_use",
        content=[SimpleNamespace(type="tool_use", name=name, input=tool_input, id=tool_id)],
        usage=SimpleNamespace(input_tokens=100, output_tokens=50),
    )


class FakeLLM:
    """Stands in for TracedLLM: same create(label, **kwargs) interface."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls = []

    def create(self, label: str, **kwargs):
        self.calls.append({"label": label, **kwargs})
        return self.responses.pop(0)


def make_signal() -> StrategySignal:
    return StrategySignal(
        strategy="momentum",
        ticker="TEST",
        as_of=date(2024, 6, 3),
        action=Action.BUY,
        score=0.7,
        metrics=make_metrics(),
        rationale="momentum above threshold",
    )


BULL = {"sentiment": 0.6, "key_factors": ["strong demand"], "confidence": 0.8}
BEAR = {"sentiment": -0.2, "key_factors": ["valuation stretched"], "confidence": 0.6}


class TestPromptContract:
    """Mathematical Hallucination Mitigation Contract, applied to BOTH sub-calls."""

    @pytest.mark.parametrize("stance", ["bull", "bear"])
    def test_prompt_has_no_arithmetic_expressions(self, stance):
        prompt = build_case_prompt(make_metrics(), stance)
        assert not ARITHMETIC_PATTERN.search(prompt), prompt

    @pytest.mark.parametrize("stance", ["bull", "bear"])
    def test_prompt_forbids_computing_numbers(self, stance):
        prompt = build_case_prompt(make_metrics(), stance)
        assert "Do not compute" in prompt

    @pytest.mark.parametrize("stance", ["bull", "bear"])
    def test_prompt_carries_precomputed_metrics_and_stance(self, stance):
        prompt = build_case_prompt(make_metrics(), stance)
        assert "TEST" in prompt
        assert "15.0" in prompt  # pre-computed P/E from QuantNode
        assert stance in prompt.lower()


class TestConsensus:
    def test_agreement_keeps_confidence(self):
        bull = CaseOutput(stance="bull", sentiment=0.5, key_factors=["a"], confidence=0.8)
        bear = CaseOutput(stance="bear", sentiment=0.5, key_factors=["b"], confidence=0.6)
        out = consensus(bull, bear)
        assert out.sentiment == pytest.approx(0.5)
        assert out.confidence == pytest.approx(0.7)  # mean, undiscounted

    def test_full_disagreement_zeroes_confidence(self):
        bull = CaseOutput(stance="bull", sentiment=1.0, key_factors=["a"], confidence=0.9)
        bear = CaseOutput(stance="bear", sentiment=-1.0, key_factors=["b"], confidence=0.9)
        out = consensus(bull, bear)
        assert out.sentiment == pytest.approx(0.0)
        assert out.confidence == pytest.approx(0.0)

    def test_notes_summarize_both_cases(self):
        bull = CaseOutput(stance="bull", sentiment=0.6, key_factors=["strong demand"], confidence=0.8)
        bear = CaseOutput(stance="bear", sentiment=-0.2, key_factors=["valuation stretched"], confidence=0.6)
        out = consensus(bull, bear)
        assert "Bull" in out.notes and "Bear" in out.notes
        assert "strong demand" in out.notes
        assert "valuation stretched" in out.notes


class TestAnalysisNode:
    def test_runs_bull_then_bear_and_enriches_signal(self):
        llm = FakeLLM([text_response(BULL), text_response(BEAR)])
        node = AnalysisNode(llm, LLM_CONFIG)

        enriched = node.analyze(make_signal())

        assert [c["label"] for c in llm.calls] == ["bull_case", "bear_case"]
        # disagreement (0.6 - -0.2)/2 = 0.4 discounts mean confidence 0.7 -> 0.42
        assert enriched.confidence == pytest.approx(0.42)
        assert "strong demand" in enriched.qualitative_notes
        assert "valuation stretched" in enriched.qualitative_notes
        # quantitative fields untouched
        assert enriched.action is Action.BUY
        assert enriched.score == 0.7

    def test_calls_carry_tools_schema_and_config(self):
        llm = FakeLLM([text_response(BULL), text_response(BEAR)])
        AnalysisNode(llm, LLM_CONFIG).analyze(make_signal())

        call = llm.calls[0]
        assert call["model"] == "claude-sonnet-5"
        assert call["max_tokens"] == 2048
        assert {t["name"] for t in call["tools"]} == {
            "pe_ratio", "pb_ratio", "cumulative_return", "max_drawdown"
        }
        assert call["output_config"]["format"]["type"] == "json_schema"

    def test_tool_use_round_trip(self):
        llm = FakeLLM([
            tool_use_response("pe_ratio", {"price": 100.0, "eps": 5.0}, "tu_1"),
            text_response(BULL),
            text_response(BEAR),
        ])
        node = AnalysisNode(llm, LLM_CONFIG)

        enriched = node.analyze(make_signal())

        assert len(llm.calls) == 3
        followup_messages = llm.calls[1]["messages"]
        tool_results = followup_messages[-1]["content"]
        assert tool_results[0]["type"] == "tool_result"
        assert tool_results[0]["tool_use_id"] == "tu_1"
        assert tool_results[0]["content"] == "20.0"
        assert enriched.confidence is not None

    def test_out_of_range_llm_output_rejected(self):
        bad = {"sentiment": 3.0, "key_factors": ["x"], "confidence": 0.5}
        llm = FakeLLM([text_response(bad)])
        with pytest.raises(ValueError, match="sentiment"):
            AnalysisNode(llm, LLM_CONFIG).analyze(make_signal())
