"""Cost/latency tracing for every LLM call, appended to a local JSONL file.

LangSmith (or another tracer) can be swapped in behind this same wrapper later
without touching call sites.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# (input, output) USD per million tokens; sticker prices, not intro discounts.
_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-sonnet-5": (3.0, 15.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-opus-4-8": (5.0, 25.0),
}


def _estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    prices = _PRICES_PER_MTOK.get(model)
    if prices is None:
        return None
    input_price, output_price = prices
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


class TracedLLM:
    """Wraps an Anthropic-compatible client; every create() is timed and logged."""

    def __init__(self, client: Any, trace_path: str | Path):
        self._client = client
        self.trace_path = Path(trace_path)

    def create(self, label: str, **kwargs: Any) -> Any:
        started = time.perf_counter()
        response = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - started) * 1000

        usage = response.usage
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "label": label,
            "model": response.model,
            "latency_ms": round(latency_ms, 1),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "est_cost_usd": _estimate_cost_usd(
                response.model, usage.input_tokens, usage.output_tokens
            ),
        }
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        return response
