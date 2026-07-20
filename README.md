# investment-agent

Multi-strategy stock investment agent built as a **deterministic pipeline with LLM reasoning nodes**. Strategies are config-driven; all math is computed in Python (never by an LLM); trade execution is isolated behind a single typed call site.

```
Config ──► Strategy Router
               └─ [for each active strategy]
                   └─ DataFetcher ─► QuantNode (Python math) ─► AnalysisNode (Phase 2: LLM Bull/Bear debate)
                                                                      └─ StrategySignal (typed struct)
               └─ SignalAggregator ─► RiskFilter ─► [Human gate] ─► ExecutionNode ─► Robinhood MCP (Phase 4)
```

## Status: Phase 1 — Abstract Foundation + Sandbox

Pure Python, **no LLM calls, no external API calls**. Mock/cached data, two strategies (Value, Momentum), backtest runner, and a log-only sandbox `ExecutionNode`.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
```

## Run

```bash
# Backtest both strategies over historical windows (synthetic data unless cache is seeded)
python -m investment_agent.backtest.runner --config config/strategies.yaml \
    --tickers NVDA AAPL --start 2023-01-01 --end 2024-12-31

# One end-to-end sandbox pipeline pass (logs what WOULD execute — never trades)
python -m investment_agent.pipeline.run --config config/strategies.yaml --tickers NVDA AAPL

# Optional: seed the local data cache with real history (the only network-touching code;
# runs manually, never from the pipeline)
uv pip install -e ".[seed]"
python scripts/seed_cache.py --tickers NVDA AAPL --start 2020-01-01 --end 2025-01-01
```

## Tests

```bash
pytest
```

All tests run behind a socket-level no-network guard, proving the pipeline makes zero external calls.

## Execution isolation contract

1. `ExecutionNode.execute()` accepts only a typed `TradeOrder` — no strings, no dicts.
2. `execution_mode` (`sandbox | paper | live`) comes from config; Phase 1 supports `sandbox` only, which appends a `would_execute` line to the audit log and does nothing else.
3. Broker write access (Phase 4, Robinhood MCP) will be imported **only** inside the execution node module.
