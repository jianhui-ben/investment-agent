"""AnalysisNode: a contained Bull/Bear debate over one ticker's verified metrics.

Two short LLM sub-calls argue opposing cases; a deterministic Python consensus
reconciles them into `StrategySignal.qualitative_notes` and `.confidence`.
The debate's blast radius is exactly those two fields — the quantitative
pipeline around it is untouched.

Mathematical Hallucination Mitigation Contract (enforced here):
- Both prompts carry only pre-computed QuantNode metrics and forbid computing
  new numbers; any needed calculation goes through the finance_math tools.
- Output is schema-constrained JSON, validated again in Python.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from investment_agent.config import LLMConfig
from investment_agent.models import QuantMetrics, StrategySignal
from investment_agent.tools.finance_math import FINANCE_TOOLS, execute_tool

_MAX_TOOL_ROUNDS = 4

_CASE_SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {
            "type": "number",
            "description": "Overall qualitative sentiment from your stance, -1 (deeply bearish) to 1 (deeply bullish)",
        },
        "key_factors": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The 2-4 strongest qualitative factors supporting your case",
        },
        "confidence": {
            "type": "number",
            "description": "How confident you are in this case, 0 to 1",
        },
    },
    "required": ["sentiment", "key_factors", "confidence"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = (
    "You are a financial analyst on an investment research desk. You argue one "
    "side of an investment debate based on verified quantitative metrics and "
    "your knowledge of the company's business. Do not compute or estimate any "
    "numbers yourself — every metric you need is provided, and any additional "
    "calculation must go through the provided tools."
)

_STANCE_ASK = {
    "bull": "Argue the strongest bull case: why the qualitative picture supports owning this stock.",
    "bear": "Argue the strongest bear case: why the qualitative picture argues against owning this stock.",
}


@dataclass(frozen=True)
class CaseOutput:
    stance: str
    sentiment: float  # -1..1
    key_factors: list[str]
    confidence: float  # 0..1


@dataclass(frozen=True)
class AnalysisOutput:
    sentiment: float
    key_factors: list[str]
    confidence: float
    notes: str


def build_case_prompt(metrics: QuantMetrics, stance: str) -> str:
    f = metrics.fundamentals
    returns_lines = "\n".join(
        f"- {horizon} return: {value:+.1%}" for horizon, value in sorted(metrics.returns.items())
    )
    return (
        f"Company: {metrics.ticker} ({f.sector})\n"
        f"As of {metrics.as_of.isoformat()}, verified quantitative metrics "
        f"(pre-computed in Python by QuantNode):\n"
        f"- closing price: ${metrics.close:,.2f}\n"
        f"- P/E: {f.pe:.1f}\n"
        f"- P/B: {f.pb:.1f}\n"
        f"- market cap: ${f.market_cap_b:,.1f}B\n"
        f"{returns_lines}\n"
        f"- momentum score: {metrics.momentum_score:.2f} (0 to 1)\n"
        f"- max drawdown over window: {metrics.max_drawdown:+.1%}\n\n"
        f"{_STANCE_ASK[stance]}\n"
        "Base your argument on the metrics above and qualitative factors you know "
        "about the business. Do not compute or estimate any numbers — use only the "
        "metrics provided, or call a tool if a calculation is genuinely needed."
    )


def consensus(bull: CaseOutput, bear: CaseOutput) -> AnalysisOutput:
    sentiment = (bull.sentiment + bear.sentiment) / 2
    disagreement = abs(bull.sentiment - bear.sentiment) / 2  # 0..1
    confidence = ((bull.confidence + bear.confidence) / 2) * (1 - disagreement)
    notes = (
        f"Bull ({bull.sentiment:+.2f}, conf {bull.confidence:.2f}): "
        f"{'; '.join(bull.key_factors)}. "
        f"Bear ({bear.sentiment:+.2f}, conf {bear.confidence:.2f}): "
        f"{'; '.join(bear.key_factors)}."
    )
    return AnalysisOutput(
        sentiment=sentiment,
        key_factors=bull.key_factors + bear.key_factors,
        confidence=confidence,
        notes=notes,
    )


class AnalysisNode:
    def __init__(self, llm, config: LLMConfig):
        self.llm = llm
        self.config = config

    def analyze(self, signal: StrategySignal) -> StrategySignal:
        bull = self._run_case(signal.metrics, "bull")
        bear = self._run_case(signal.metrics, "bear")
        outcome = consensus(bull, bear)
        return replace(
            signal,
            qualitative_notes=outcome.notes,
            confidence=outcome.confidence,
        )

    def _run_case(self, metrics: QuantMetrics, stance: str) -> CaseOutput:
        messages = [{"role": "user", "content": build_case_prompt(metrics, stance)}]
        for _ in range(_MAX_TOOL_ROUNDS):
            response = self.llm.create(
                label=f"{stance}_case",
                model=self.config.model,
                max_tokens=self.config.analysis_node_max_tokens,
                system=_SYSTEM_PROMPT,
                messages=messages,
                tools=FINANCE_TOOLS,
                output_config={"format": {"type": "json_schema", "schema": _CASE_SCHEMA}},
            )
            if response.stop_reason == "tool_use":
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": self._tool_results(response)})
                continue
            text = next(b.text for b in response.content if b.type == "text")
            return self._validated(stance, json.loads(text))
        raise RuntimeError(f"{stance} case exceeded {_MAX_TOOL_ROUNDS} tool-call rounds")

    @staticmethod
    def _tool_results(response) -> list[dict]:
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            try:
                value = execute_tool(block.name, block.input)
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": str(value)}
                )
            except ValueError as error:
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(error),
                        "is_error": True,
                    }
                )
        return results

    @staticmethod
    def _validated(stance: str, data: dict) -> CaseOutput:
        sentiment = float(data["sentiment"])
        confidence = float(data["confidence"])
        key_factors = [str(factor) for factor in data["key_factors"]]
        if not -1.0 <= sentiment <= 1.0:
            raise ValueError(f"{stance} sentiment out of [-1, 1]: {sentiment}")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"{stance} confidence out of [0, 1]: {confidence}")
        return CaseOutput(
            stance=stance, sentiment=sentiment, key_factors=key_factors, confidence=confidence
        )
