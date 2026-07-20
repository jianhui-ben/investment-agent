"""Financial math as callable tools. The LLM calls these — it never computes
inline (Mathematical Hallucination Mitigation Contract)."""

from __future__ import annotations

from typing import Any, Mapping


def pe_ratio(price: float, eps: float) -> float:
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    return price / eps


def pb_ratio(price: float, book_value_per_share: float) -> float:
    if book_value_per_share <= 0:
        raise ValueError(f"book_value_per_share must be positive, got {book_value_per_share}")
    return price / book_value_per_share


def cumulative_return(start_price: float, end_price: float) -> float:
    if start_price <= 0:
        raise ValueError(f"start_price must be positive, got {start_price}")
    return end_price / start_price - 1


def max_drawdown(closes: list[float]) -> float:
    if not closes:
        raise ValueError("closes must be non-empty")
    peak = closes[0]
    worst = 0.0
    for close in closes:
        peak = max(peak, close)
        worst = min(worst, close / peak - 1)
    return worst


_FUNCTIONS = {
    "pe_ratio": pe_ratio,
    "pb_ratio": pb_ratio,
    "cumulative_return": cumulative_return,
    "max_drawdown": max_drawdown,
}


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


FINANCE_TOOLS: list[dict[str, Any]] = [
    _tool(
        "pe_ratio",
        "Compute the price-to-earnings ratio. Call this instead of dividing price by EPS yourself.",
        {
            "price": {"type": "number", "description": "Current share price"},
            "eps": {"type": "number", "description": "Earnings per share (must be positive)"},
        },
    ),
    _tool(
        "pb_ratio",
        "Compute the price-to-book ratio. Call this instead of dividing price by book value yourself.",
        {
            "price": {"type": "number", "description": "Current share price"},
            "book_value_per_share": {"type": "number", "description": "Book value per share"},
        },
    ),
    _tool(
        "cumulative_return",
        "Compute the return between two prices. Call this instead of computing it yourself.",
        {
            "start_price": {"type": "number", "description": "Price at the start of the period"},
            "end_price": {"type": "number", "description": "Price at the end of the period"},
        },
    ),
    _tool(
        "max_drawdown",
        "Compute the maximum peak-to-trough drawdown of a price series. "
        "Call this instead of computing it yourself.",
        {
            "closes": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Chronological closing prices",
            },
        },
    ),
]


def execute_tool(name: str, tool_input: Mapping[str, Any]) -> float:
    fn = _FUNCTIONS.get(name)
    if fn is None:
        raise ValueError(f"unknown finance tool {name!r}; available: {sorted(_FUNCTIONS)}")
    return fn(**tool_input)
