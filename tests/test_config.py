from pathlib import Path

import pytest

from investment_agent.config import load_config
from investment_agent.models import ExecutionMode

REPO_ROOT = Path(__file__).resolve().parents[1]

VALID_YAML = """
system:
  execution_mode: sandbox
  require_human_approval: true
  audit_log_path: logs/trades.jsonl

strategies:
  active: [value, momentum]
  value:
    enabled: true
    weight: 0.5
    params:
      pe_max: 20
      pb_max: 2.0
      min_market_cap_b: 5
  momentum:
    enabled: true
    weight: 0.5
    params:
      lookback_days: 20
      min_momentum_score: 0.6
  swing:
    enabled: false
    weight: 0.0
    params: {}

risk:
  max_position_size_pct: 0.05
  max_sector_concentration_pct: 0.30
  daily_loss_limit_pct: 0.02
  portfolio_value_usd: 100000
"""


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "strategies.yaml"
    path.write_text(text)
    return path


class TestLoadConfig:
    def test_loads_system_section(self, tmp_path):
        config = load_config(write_yaml(tmp_path, VALID_YAML))
        assert config.system.execution_mode is ExecutionMode.SANDBOX
        assert config.system.require_human_approval is True
        assert config.system.audit_log_path == Path("logs/trades.jsonl")

    def test_loads_only_active_strategies_with_params(self, tmp_path):
        config = load_config(write_yaml(tmp_path, VALID_YAML))
        names = [s.name for s in config.active_strategies]
        assert names == ["value", "momentum"]
        value = config.active_strategies[0]
        assert value.weight == 0.5
        assert value.params["pe_max"] == 20

    def test_loads_risk_limits(self, tmp_path):
        config = load_config(write_yaml(tmp_path, VALID_YAML))
        assert config.risk.max_position_size_pct == 0.05
        assert config.risk.portfolio_value_usd == 100000

    def test_active_strategy_missing_definition_rejected(self, tmp_path):
        bad = VALID_YAML.replace("active: [value, momentum]", "active: [value, ghost]")
        with pytest.raises(ValueError, match="ghost"):
            load_config(write_yaml(tmp_path, bad))

    def test_active_but_disabled_strategy_rejected(self, tmp_path):
        bad = VALID_YAML.replace(
            "  momentum:\n    enabled: true", "  momentum:\n    enabled: false"
        )
        with pytest.raises(ValueError, match="momentum"):
            load_config(write_yaml(tmp_path, bad))

    def test_invalid_execution_mode_rejected(self, tmp_path):
        bad = VALID_YAML.replace("execution_mode: sandbox", "execution_mode: turbo")
        with pytest.raises(ValueError, match="turbo"):
            load_config(write_yaml(tmp_path, bad))

    def test_repo_template_config_is_valid(self):
        config = load_config(REPO_ROOT / "config" / "strategies.yaml")
        assert config.system.execution_mode is ExecutionMode.SANDBOX
        assert [s.name for s in config.active_strategies] == ["value", "momentum"]


LLM_YAML = VALID_YAML + """
llm:
  enabled: true
  model: claude-sonnet-5
  analysis_node_max_tokens: 2048
  trace_path: logs/llm_trace.jsonl
"""


class TestLLMConfig:
    def test_parses_llm_section(self, tmp_path):
        config = load_config(write_yaml(tmp_path, LLM_YAML))
        assert config.llm.enabled is True
        assert config.llm.model == "claude-sonnet-5"
        assert config.llm.analysis_node_max_tokens == 2048
        assert config.llm.trace_path == Path("logs/llm_trace.jsonl")

    def test_defaults_to_disabled_when_section_absent(self, tmp_path):
        config = load_config(write_yaml(tmp_path, VALID_YAML))
        assert config.llm.enabled is False
        assert config.llm.model == "claude-sonnet-5"

    def test_repo_template_has_llm_section_disabled(self):
        config = load_config(REPO_ROOT / "config" / "strategies.yaml")
        assert config.llm.enabled is False
        assert config.llm.model == "claude-sonnet-5"
