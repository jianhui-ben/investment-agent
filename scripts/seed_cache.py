"""Seed the local data cache with real history via yfinance.

This is the ONLY network-touching code in Phase 1. It runs manually, never from
the pipeline — sandbox runs read the cache (or synthetic data) exclusively.

Usage:
    uv pip install -e ".[seed]"
    python scripts/seed_cache.py --tickers NVDA AAPL --start 2020-01-01 --end 2025-01-01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def seed(tickers: list[str], start: str, end: str, cache_dir: Path) -> None:
    import yfinance as yf

    cache_dir.mkdir(parents=True, exist_ok=True)
    for ticker in tickers:
        asset = yf.Ticker(ticker)
        history = asset.history(start=start, end=end, auto_adjust=True)
        history = history.rename(
            columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
        )[["open", "high", "low", "close", "volume"]]
        history.index = history.index.tz_localize(None)
        history.index.name = "date"
        history.to_csv(cache_dir / f"{ticker}.csv")

        info = asset.info
        fundamentals = {
            "pe": float(info.get("trailingPE") or 0.0),
            "pb": float(info.get("priceToBook") or 0.0),
            "market_cap_b": float(info.get("marketCap") or 0.0) / 1e9,
            "sector": info.get("sector") or "Unknown",
        }
        (cache_dir / f"{ticker}_fundamentals.json").write_text(json.dumps(fundamentals, indent=2))
        print(f"seeded {ticker}: {len(history)} rows, fundamentals {fundamentals}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tickers", nargs="+", required=True)
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-01-01")
    parser.add_argument("--cache-dir", default="data/cache", type=Path)
    args = parser.parse_args()
    seed(args.tickers, args.start, args.end, args.cache_dir)


if __name__ == "__main__":
    main()
