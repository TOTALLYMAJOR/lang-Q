"""Runnable demo: one in-band quote, one out-of-band quote with human approval.

Usage:
    python -m agent.demo              # scripted reviewer decisions
    python -m agent.demo --interactive  # you play the reviewer at the pause

Runs fully offline by default (deterministic planner, $0). Set
OPENAI_API_KEY to drive the same graph with a live chat model instead.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from agent.graph import build_graph, interrupt_payload, resume_quote, run_quote, sqlite_checkpointer
from agent.tracing import write_trace_csv

TRACE_PATH = Path("traces/run_traces.csv")


def _banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def scenario_in_band(graph) -> dict:
    _banner("Scenario A — in-band quote (no human review needed)")
    request = {
        "segment": "Mid-Market",
        "items": [
            {"product_id": "CRM-CORE", "quantity": 25},
            {"product_id": "CRM-ANALYTICS", "quantity": 25},
            {"product_id": "SUPPORT-PREM", "quantity": 1},
        ],
        "requested_discount_pct": 12.0,
    }
    print("Request:", json.dumps(request, indent=2))
    result, _ = run_quote(graph, request, thread_id="demo-in-band")
    print("\n--- Guidance ---")
    print(result["guidance"])
    print(f"\nStatus: {result['status']}")
    return result


def scenario_out_of_band(graph, interactive: bool) -> dict:
    _banner("Scenario B — out-of-band discount (pauses for human approval)")
    request = {
        "segment": "SMB",
        "items": [
            {"product_id": "CRM-CORE", "quantity": 15},
            {"product_id": "BILL-STD", "quantity": 1},
        ],
        "requested_discount_pct": 25.0,
    }
    print("Request:", json.dumps(request, indent=2))
    result, config = run_quote(graph, request, thread_id="demo-out-of-band")

    payload = interrupt_payload(result)
    if payload is None:
        print("\nUnexpected: run did not pause for review.")
        print(result.get("guidance", ""))
        return result

    print("\n--- Paused: human review required ---")
    for reason in payload["reasons"]:
        print(f"  • {reason}")
    print(f"  List total: ${payload['pricing']['list_total']:,.2f} | "
          f"Requested discount: {payload['requested_discount_pct']}%")

    if interactive:
        print("\nReviewer decision: [a]pprove as-is, [o]verride discount, [r]eject")
        choice = input("> ").strip().lower()
        if choice.startswith("o"):
            pct = float(input("Override discount %: ").strip())
            decision = {"decision": "override", "discount_pct": pct,
                        "reviewer": "demo-reviewer", "note": "Capped at band maximum."}
        elif choice.startswith("r"):
            decision = {"decision": "reject", "reviewer": "demo-reviewer",
                        "note": "Discount not justified."}
        else:
            decision = {"decision": "approve", "reviewer": "demo-reviewer",
                        "note": "Strategic account; approved as requested."}
    else:
        decision = {"decision": "override", "discount_pct": 10.0,
                    "reviewer": "demo-reviewer", "note": "Capped at SMB band maximum."}
        print(f"\nScripted reviewer decision: {decision}")

    final = resume_quote(graph, config, decision)
    print("\n--- Guidance after resume ---")
    print(final["guidance"])
    print(f"\nStatus: {final['status']}")
    return final


def scenario_invalid(graph) -> dict:
    _banner("Scenario C — invalid configuration (caught, never quoted as valid)")
    request = {
        "segment": "Enterprise",
        "items": [
            {"product_id": "BILL-ADV", "quantity": 1},  # requires INT-API (R-COMPAT-01)
            {"product_id": "SUPPORT-BASIC", "quantity": 1},
            {"product_id": "SUPPORT-PREM", "quantity": 1},  # mutually exclusive (R-COMPAT-04)
        ],
        "requested_discount_pct": 10.0,
    }
    print("Request:", json.dumps(request, indent=2))
    result, config = run_quote(graph, request, thread_id="demo-invalid")
    payload = interrupt_payload(result)
    if payload is not None:
        print("\n--- Paused: human review required ---")
        for reason in payload["reasons"]:
            print(f"  • {reason}")
        decision = {"decision": "approve", "reviewer": "demo-reviewer",
                    "note": "Trying to approve anyway (guardrail should still block)."}
        print(f"\nScripted reviewer decision: {decision}")
        result = resume_quote(graph, config, decision)
    print("\n--- Guidance ---")
    print(result["guidance"])
    print(f"\nStatus: {result['status']}  (guardrail: invalid configs end as needs_fix)")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="CPQ Pricing Guidance Agent demo")
    parser.add_argument("--interactive", action="store_true",
                        help="Prompt for the reviewer decision at the approval pause")
    parser.add_argument("--db", default=None,
                        help="SQLite checkpoint path (default: temp file)")
    args = parser.parse_args()

    db_path = args.db or str(Path(tempfile.mkdtemp()) / "demo_checkpoints.sqlite")
    graph = build_graph(checkpointer=sqlite_checkpointer(db_path))
    print(f"Checkpoint DB: {db_path}")

    results = [
        scenario_in_band(graph),
        scenario_out_of_band(graph, interactive=args.interactive),
        scenario_invalid(graph),
    ]

    for result in results:
        write_trace_csv(TRACE_PATH, result)
    print(f"\nTrace rows appended to {TRACE_PATH} (per-node latency + per-run cost).")


if __name__ == "__main__":
    main()
