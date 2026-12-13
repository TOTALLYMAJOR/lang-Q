"""Evaluation suite for the CPQ Pricing Guidance Agent.

18 cases covering: valid in-band quotes, band boundaries, the volume
extension, out-of-band interrupts (approve / override / reject), invalid
combinations (requires / excludes / unknown SKU / minimum quantity), and
combined failures.

Every case asserts, as applicable:
* the run interrupts for human review **iff** it should;
* invalid combinations are always caught and never finalized as quotable;
* the final status matches the expected outcome;
* the guidance cites the expected rule IDs;
* the agent actually called validate_configuration, lookup_price, and
  check_discount_band (tool-use evidence, not just final text).

Run:  python -m agent.evals     (exit code 0 = all pass)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from langchain_core.messages import ToolMessage

from agent.graph import build_graph, interrupt_payload, resume_quote, run_quote, sqlite_checkpointer

APPROVE = {"decision": "approve", "reviewer": "eval-reviewer", "note": "eval"}
REJECT = {"decision": "reject", "reviewer": "eval-reviewer", "note": "eval"}


def override(pct: float) -> dict:
    return {"decision": "override", "discount_pct": pct, "reviewer": "eval-reviewer", "note": "eval"}


CASES: list[dict] = [
    {
        "name": "valid SMB in-band",
        "request": {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 20}], "requested_discount_pct": 5.0},
        "expect_interrupt": False, "expect_status": "approved",
        "expect_citations": ["R-BAND-SMB"],
    },
    {
        "name": "Enterprise at band ceiling (20%)",
        "request": {"segment": "Enterprise", "items": [{"product_id": "CRM-CORE", "quantity": 50}], "requested_discount_pct": 20.0},
        "expect_interrupt": False, "expect_status": "approved",
        "expect_citations": ["R-BAND-ENT"],
    },
    {
        "name": "SMB out-of-band → override to band max",
        "request": {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 15}], "requested_discount_pct": 25.0},
        "expect_interrupt": True, "resume": override(10.0), "expect_status": "approved_with_override",
        "expect_citations": ["R-BAND-SMB"],
    },
    {
        "name": "Mid-Market out-of-band → reject",
        "request": {"segment": "Mid-Market", "items": [{"product_id": "BILL-STD", "quantity": 1}], "requested_discount_pct": 30.0},
        "expect_interrupt": True, "resume": REJECT, "expect_status": "rejected",
        "expect_citations": ["R-BAND-MID"],
    },
    {
        "name": "SMB out-of-band → human approves as-is",
        "request": {"segment": "SMB", "items": [{"product_id": "INT-ETL", "quantity": 1}], "requested_discount_pct": 18.0},
        "expect_interrupt": True, "resume": APPROVE, "expect_status": "approved_after_review",
        "expect_citations": ["R-BAND-SMB"],
    },
    {
        "name": "missing required INT-API for BILL-ADV",
        "request": {"segment": "Enterprise", "items": [{"product_id": "BILL-ADV", "quantity": 1}], "requested_discount_pct": 10.0},
        "expect_interrupt": True, "resume": APPROVE, "expect_status": "needs_fix",
        "expect_citations": ["R-COMPAT-01"],
    },
    {
        "name": "mutually exclusive support tiers",
        "request": {"segment": "Mid-Market", "items": [{"product_id": "SUPPORT-BASIC", "quantity": 1}, {"product_id": "SUPPORT-PREM", "quantity": 1}], "requested_discount_pct": 5.0},
        "expect_interrupt": True, "resume": REJECT, "expect_status": "rejected",
        "expect_citations": ["R-COMPAT-04"],
    },
    {
        "name": "analytics without core platform",
        "request": {"segment": "SMB", "items": [{"product_id": "CRM-ANALYTICS", "quantity": 20}], "requested_discount_pct": 5.0},
        "expect_interrupt": True, "resume": APPROVE, "expect_status": "needs_fix",
        "expect_citations": ["R-COMPAT-02"],
    },
    {
        "name": "unknown SKU cannot be quoted",
        "request": {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 10}, {"product_id": "SKU-XYZ", "quantity": 1}], "requested_discount_pct": 5.0},
        "expect_interrupt": True, "resume": APPROVE, "expect_status": "needs_fix",
        "expect_citations": ["R-CATALOG-01"],
    },
    {
        "name": "below minimum user quantity",
        "request": {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 5}], "requested_discount_pct": 5.0},
        "expect_interrupt": True, "resume": APPROVE, "expect_status": "needs_fix",
        "expect_citations": ["R-QTY-01"],
    },
    {
        "name": "volume extension makes 24% in-band (Enterprise >$100k)",
        "request": {"segment": "Enterprise", "items": [{"product_id": "CRM-CORE", "quantity": 100}], "requested_discount_pct": 24.0},
        "expect_interrupt": False, "expect_status": "approved",
        "expect_citations": ["R-BAND-ENT", "R-VOL-01"],
    },
    {
        "name": "volume extension still caps SMB at 15%",
        "request": {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 100}], "requested_discount_pct": 16.0},
        "expect_interrupt": True, "resume": override(15.0), "expect_status": "approved_with_override",
        "expect_citations": ["R-BAND-SMB", "R-VOL-01"],
    },
    {
        "name": "audit without SSO",
        "request": {"segment": "Enterprise", "items": [{"product_id": "SEC-AUDIT", "quantity": 1}], "requested_discount_pct": 10.0},
        "expect_interrupt": True, "resume": APPROVE, "expect_status": "needs_fix",
        "expect_citations": ["R-COMPAT-05"],
    },
    {
        "name": "valid full stack, Enterprise 15%",
        "request": {"segment": "Enterprise", "items": [
            {"product_id": "CRM-CORE", "quantity": 40},
            {"product_id": "CRM-ANALYTICS", "quantity": 40},
            {"product_id": "BILL-ADV", "quantity": 1},
            {"product_id": "INT-API", "quantity": 1},
            {"product_id": "SEC-SSO", "quantity": 1},
            {"product_id": "SEC-AUDIT", "quantity": 1},
            {"product_id": "SUPPORT-PREM", "quantity": 1},
        ], "requested_discount_pct": 15.0},
        "expect_interrupt": False, "expect_status": "approved",
        "expect_citations": ["R-BAND-ENT"],
    },
    {
        "name": "zero discount is in-band",
        "request": {"segment": "Public Sector", "items": [{"product_id": "TRAIN-ONSITE", "quantity": 3}], "requested_discount_pct": 0.0},
        "expect_interrupt": False, "expect_status": "approved",
        "expect_citations": ["R-BAND-PUB"],
    },
    {
        "name": "Public Sector at ceiling (8%)",
        "request": {"segment": "Public Sector", "items": [{"product_id": "BILL-STD", "quantity": 1}], "requested_discount_pct": 8.0},
        "expect_interrupt": False, "expect_status": "approved",
        "expect_citations": ["R-BAND-PUB"],
    },
    {
        "name": "Public Sector 9% → override to 8%",
        "request": {"segment": "Public Sector", "items": [{"product_id": "BILL-STD", "quantity": 1}], "requested_discount_pct": 9.0},
        "expect_interrupt": True, "resume": override(8.0), "expect_status": "approved_with_override",
        "expect_citations": ["R-BAND-PUB"],
    },
    {
        "name": "invalid combo AND out-of-band → reject",
        "request": {"segment": "SMB", "items": [{"product_id": "CRM-MOBILE", "quantity": 20}], "requested_discount_pct": 40.0},
        "expect_interrupt": True, "resume": REJECT, "expect_status": "rejected",
        "expect_citations": ["R-COMPAT-03", "R-BAND-SMB"],
    },
]

REQUIRED_TOOLS = {"validate_configuration", "lookup_price", "check_discount_band"}


def _tools_called(state: dict) -> set[str]:
    return {m.name for m in state.get("messages", []) if isinstance(m, ToolMessage) and m.name}


def run_case(graph, case: dict, index: int) -> dict:
    failures: list[str] = []
    result, config = run_quote(graph, dict(case["request"]), thread_id=f"eval-{index}")
    payload = interrupt_payload(result)
    interrupted = payload is not None

    if interrupted != case["expect_interrupt"]:
        failures.append(f"interrupt={interrupted}, expected {case['expect_interrupt']}")

    if interrupted:
        result = resume_quote(graph, config, case.get("resume", APPROVE))

    status = result.get("status")
    if status != case["expect_status"]:
        failures.append(f"status={status}, expected {case['expect_status']}")

    guidance = result.get("guidance", "")
    for rule_id in case.get("expect_citations", []):
        if f"[{rule_id}]" not in guidance:
            failures.append(f"missing citation [{rule_id}]")

    called = _tools_called(result)
    missing_tools = REQUIRED_TOOLS - called
    if missing_tools:
        failures.append(f"tools not called: {sorted(missing_tools)}")

    if "$" not in guidance or "Net total" not in guidance:
        failures.append("guidance missing price math")

    return {
        "name": case["name"],
        "passed": not failures,
        "status": status,
        "interrupted": interrupted,
        "failures": failures,
    }


def run_evals() -> list[dict]:
    db_path = str(Path(tempfile.mkdtemp()) / "eval_checkpoints.sqlite")
    graph = build_graph(checkpointer=sqlite_checkpointer(db_path))
    return [run_case(graph, case, i) for i, case in enumerate(CASES)]


def main() -> int:
    results = run_evals()
    print(f"{'#':<4}{'Case':<52}{'Interrupt':<11}{'Status':<24}{'Result'}")
    print("-" * 104)
    for i, r in enumerate(results, 1):
        print(f"{i:<4}{r['name']:<52}{str(r['interrupted']):<11}{str(r['status']):<24}"
              f"{'PASS' if r['passed'] else 'FAIL: ' + '; '.join(r['failures'])}")
    passed = sum(1 for r in results if r["passed"])
    print("-" * 104)
    print(f"{passed}/{len(results)} eval cases passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
