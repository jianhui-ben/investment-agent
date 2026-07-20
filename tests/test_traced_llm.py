import json
from types import SimpleNamespace

from investment_agent.llm.traced import TracedLLM


class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            model=kwargs["model"],
            content=[SimpleNamespace(type="text", text="{}")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1000, output_tokens=500),
        )


class FakeClient:
    def __init__(self):
        self.messages = FakeMessages()


class TestTracedLLM:
    def test_forwards_call_and_returns_response(self, tmp_path):
        client = FakeClient()
        llm = TracedLLM(client, trace_path=tmp_path / "trace.jsonl")
        response = llm.create(
            label="bull_case",
            model="claude-sonnet-5",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hi"}],
        )
        assert response.stop_reason == "end_turn"
        # label is trace metadata only, never forwarded to the API
        assert "label" not in client.messages.calls[0]
        assert client.messages.calls[0]["model"] == "claude-sonnet-5"

    def test_writes_trace_entry_with_cost(self, tmp_path):
        trace_path = tmp_path / "logs" / "trace.jsonl"
        llm = TracedLLM(FakeClient(), trace_path=trace_path)
        llm.create(label="bear_case", model="claude-sonnet-5", max_tokens=1024, messages=[])

        entries = [json.loads(line) for line in trace_path.read_text().splitlines()]
        assert len(entries) == 1
        entry = entries[0]
        assert entry["label"] == "bear_case"
        assert entry["model"] == "claude-sonnet-5"
        assert entry["input_tokens"] == 1000
        assert entry["output_tokens"] == 500
        assert entry["latency_ms"] >= 0
        # 1000 in @ $3/MTok + 500 out @ $15/MTok
        assert entry["est_cost_usd"] == (1000 * 3.0 + 500 * 15.0) / 1_000_000

    def test_unknown_model_has_null_cost(self, tmp_path):
        trace_path = tmp_path / "trace.jsonl"
        llm = TracedLLM(FakeClient(), trace_path=trace_path)
        llm.create(label="x", model="claude-mystery-9", max_tokens=10, messages=[])
        entry = json.loads(trace_path.read_text().splitlines()[0])
        assert entry["est_cost_usd"] is None

    def test_appends_across_calls(self, tmp_path):
        trace_path = tmp_path / "trace.jsonl"
        llm = TracedLLM(FakeClient(), trace_path=trace_path)
        llm.create(label="bull_case", model="claude-sonnet-5", max_tokens=10, messages=[])
        llm.create(label="bear_case", model="claude-sonnet-5", max_tokens=10, messages=[])
        assert len(trace_path.read_text().splitlines()) == 2
