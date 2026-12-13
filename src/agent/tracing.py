"""Per-node latency and per-run token/cost tracing.

Every node is wrapped with :func:`traced`, which appends a record to
``state["trace"]``. At the end of a run the records (plus a run summary)
are written to CSV. In offline mode token counts are 0 and cost is $0.00;
with a live model, usage is read from ``usage_metadata`` and cost is
estimated from a small, explicit price table.
"""

from __future__ import annotations

import csv
import functools
import time
from pathlib import Path

# USD per 1M tokens (estimates for tracing; override per deployment).
PRICE_TABLE_USD_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
}

CSV_FIELDS = ["run_id", "node", "latency_ms", "input_tokens", "output_tokens", "cost_usd", "model"]


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    prices = PRICE_TABLE_USD_PER_1M.get(model)
    if not prices:
        return 0.0
    return round(
        input_tokens / 1_000_000 * prices["input"] + output_tokens / 1_000_000 * prices["output"],
        6,
    )


def usage_from_messages(messages: list) -> dict:
    """Sum token usage from AIMessage usage_metadata (zeros offline)."""
    input_tokens = 0
    output_tokens = 0
    for message in messages:
        usage = getattr(message, "usage_metadata", None) or {}
        input_tokens += int(usage.get("input_tokens", 0) or 0)
        output_tokens += int(usage.get("output_tokens", 0) or 0)
    return {"input_tokens": input_tokens, "output_tokens": output_tokens}


def traced(node_name: str):
    """Decorator: time a graph node and append a trace record to state."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(state: dict) -> dict:
            start = time.perf_counter()
            update = fn(state) or {}
            latency_ms = round((time.perf_counter() - start) * 1000, 3)
            record = {"node": node_name, "latency_ms": latency_ms}
            update["trace"] = [record]
            return update

        return wrapper

    return decorator


def write_trace_csv(path: str | Path, state: dict) -> Path:
    """Append this run's trace rows + a run-summary row to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = state.get("run_id", "unknown")
    usage = state.get("usage") or {}
    model = usage.get("model", "offline-deterministic")

    rows = []
    for record in state.get("trace", []):
        rows.append(
            {
                "run_id": run_id,
                "node": record["node"],
                "latency_ms": record["latency_ms"],
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "model": model,
            }
        )
    rows.append(
        {
            "run_id": run_id,
            "node": "__run_total__",
            "latency_ms": round(sum(r["latency_ms"] for r in state.get("trace", [])), 3),
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cost_usd": usage.get("cost_usd", 0.0),
            "model": model,
        }
    )

    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    return path
