"""Typed loader for config/strategies.yaml. Switching strategies = editing YAML only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from investment_agent.models import ExecutionMode


@dataclass(frozen=True)
class SystemConfig:
    execution_mode: ExecutionMode
    require_human_approval: bool
    audit_log_path: Path


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    weight: float
    params: Mapping[str, Any]


@dataclass(frozen=True)
class RiskConfig:
    max_position_size_pct: float
    max_sector_concentration_pct: float
    daily_loss_limit_pct: float
    portfolio_value_usd: float


@dataclass(frozen=True)
class LLMConfig:
    enabled: bool
    model: str
    analysis_node_max_tokens: int
    trace_path: Path


_LLM_DEFAULTS = {
    "enabled": False,
    "model": "claude-sonnet-5",
    "analysis_node_max_tokens": 2048,
    "trace_path": "logs/llm_trace.jsonl",
}


@dataclass(frozen=True)
class Config:
    system: SystemConfig
    active_strategies: tuple[StrategyConfig, ...]
    risk: RiskConfig
    llm: LLMConfig
    raw: Mapping[str, Any]  # full parsed YAML, for sections later phases consume


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())

    system_raw = raw["system"]
    try:
        mode = ExecutionMode(system_raw["execution_mode"])
    except ValueError:
        raise ValueError(
            f"invalid execution_mode {system_raw['execution_mode']!r}; "
            f"expected one of {[m.value for m in ExecutionMode]}"
        )
    system = SystemConfig(
        execution_mode=mode,
        require_human_approval=bool(system_raw["require_human_approval"]),
        audit_log_path=Path(system_raw["audit_log_path"]),
    )

    strategies_raw = raw["strategies"]
    active_strategies = []
    for name in strategies_raw["active"]:
        definition = strategies_raw.get(name)
        if definition is None:
            raise ValueError(f"active strategy {name!r} has no definition")
        if not definition.get("enabled", False):
            raise ValueError(f"active strategy {name!r} is not enabled")
        active_strategies.append(
            StrategyConfig(
                name=name,
                weight=float(definition["weight"]),
                params=definition.get("params", {}),
            )
        )

    risk_raw = raw["risk"]
    risk = RiskConfig(
        max_position_size_pct=float(risk_raw["max_position_size_pct"]),
        max_sector_concentration_pct=float(risk_raw["max_sector_concentration_pct"]),
        daily_loss_limit_pct=float(risk_raw["daily_loss_limit_pct"]),
        portfolio_value_usd=float(risk_raw["portfolio_value_usd"]),
    )

    llm_raw = {**_LLM_DEFAULTS, **(raw.get("llm") or {})}
    llm = LLMConfig(
        enabled=bool(llm_raw["enabled"]),
        model=str(llm_raw["model"]),
        analysis_node_max_tokens=int(llm_raw["analysis_node_max_tokens"]),
        trace_path=Path(llm_raw["trace_path"]),
    )

    return Config(
        system=system,
        active_strategies=tuple(active_strategies),
        risk=risk,
        llm=llm,
        raw=raw,
    )
