import pytest

from investment_agent.tools.finance_math import (
    FINANCE_TOOLS,
    cumulative_return,
    execute_tool,
    max_drawdown,
    pb_ratio,
    pe_ratio,
)


class TestMathFunctions:
    def test_pe_ratio(self):
        assert pe_ratio(price=100.0, eps=5.0) == 20.0

    def test_pe_ratio_rejects_non_positive_eps(self):
        with pytest.raises(ValueError):
            pe_ratio(price=100.0, eps=0.0)

    def test_pb_ratio(self):
        assert pb_ratio(price=100.0, book_value_per_share=50.0) == 2.0

    def test_cumulative_return(self):
        assert cumulative_return(start_price=100.0, end_price=110.0) == pytest.approx(0.10)

    def test_max_drawdown(self):
        assert max_drawdown(closes=[100.0, 105.0, 110.0, 104.0, 99.0]) == pytest.approx(
            99.0 / 110.0 - 1
        )

    def test_max_drawdown_flat_is_zero(self):
        assert max_drawdown(closes=[100.0, 100.0]) == 0.0


class TestToolSchemas:
    def test_one_schema_per_function(self):
        names = {tool["name"] for tool in FINANCE_TOOLS}
        assert names == {"pe_ratio", "pb_ratio", "cumulative_return", "max_drawdown"}

    def test_schemas_are_strict(self):
        for tool in FINANCE_TOOLS:
            assert tool["strict"] is True
            assert tool["input_schema"]["additionalProperties"] is False
            assert set(tool["input_schema"]["required"]) == set(
                tool["input_schema"]["properties"]
            )

    def test_execute_tool_dispatches(self):
        assert execute_tool("pe_ratio", {"price": 100.0, "eps": 5.0}) == 20.0
        assert execute_tool("max_drawdown", {"closes": [100.0, 90.0]}) == pytest.approx(-0.1)

    def test_execute_tool_rejects_unknown_name(self):
        with pytest.raises(ValueError, match="unknown"):
            execute_tool("black_scholes", {})
