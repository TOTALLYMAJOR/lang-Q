"""Graph-level tests: routing, interrupt/resume, guardrails, tracing."""

import csv

import pytest
from langchain_core.messages import ToolMessage

from agent.graph import (
    RECURSION_LIMIT,
    build_graph,
    interrupt_payload,
    resume_quote,
    run_config,
    run_quote,
    sqlite_checkpointer,
)
from agent.tracing import write_trace_csv


@pytest.fixture()
def graph(tmp_path):
    return build_graph(checkpointer=sqlite_checkpointer(str(tmp_path / "cp.sqlite")))


def _tools_called(state):
    return {m.name for m in state.get("messages", []) if isinstance(m, ToolMessage) and m.name}


def test_in_band_quote_completes_without_review(graph):
    result, _ = run_quote(
        graph,
        {"segment": "Mid-Market",
         "items": [{"product_id": "CRM-CORE", "quantity": 25},
                   {"product_id": "CRM-ANALYTICS", "quantity": 25}],
         "requested_discount_pct": 12.0},
        thread_id="t-in-band",
    )
    assert interrupt_payload(result) is None
    assert result["status"] == "approved"
    assert "[R-BAND-MID]" in result["guidance"]
    assert "Net total" in result["guidance"]
    assert _tools_called(result) >= {"validate_configuration", "lookup_price", "check_discount_band"}


def test_out_of_band_interrupts_then_override_resumes(graph):
    result, config = run_quote(
        graph,
        {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 15}],
         "requested_discount_pct": 25.0},
        thread_id="t-oob",
    )
    payload = interrupt_payload(result)
    assert payload is not None
    assert payload["type"] == "pricing_review"
    assert any("R-BAND-SMB" in reason for reason in payload["reasons"])

    final = resume_quote(
        graph, config,
        {"decision": "override", "discount_pct": 10.0, "reviewer": "test", "note": "cap it"},
    )
    assert final["status"] == "approved_with_override"
    assert final["pricing"]["discount_pct"] == 10.0
    assert "Approval record" in final["guidance"]
    assert "reviewer=test" in final["guidance"]


def test_out_of_band_reject(graph):
    result, config = run_quote(
        graph,
        {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 15}],
         "requested_discount_pct": 25.0},
        thread_id="t-reject",
    )
    assert interrupt_payload(result) is not None
    final = resume_quote(graph, config, {"decision": "reject", "reviewer": "test"})
    assert final["status"] == "rejected"


def test_invalid_config_never_finalizes_as_valid(graph):
    """Guardrail: even an 'approve' click cannot quote an invalid configuration."""
    result, config = run_quote(
        graph,
        {"segment": "Enterprise", "items": [{"product_id": "BILL-ADV", "quantity": 1}],
         "requested_discount_pct": 10.0},
        thread_id="t-invalid",
    )
    assert interrupt_payload(result) is not None
    final = resume_quote(graph, config, {"decision": "approve", "reviewer": "test"})
    assert final["status"] == "needs_fix"
    assert "[R-COMPAT-01]" in final["guidance"]


def test_text_intake_offline(graph):
    result, _ = run_quote(
        graph,
        {"request_text": "Enterprise quote: CRM-CORE x30, CRM-ANALYTICS x30, 15% discount"},
        thread_id="t-text",
    )
    assert result["segment"] == "Enterprise"
    assert result["status"] == "approved"


def test_recursion_limit_is_set():
    assert run_config("any")["recursion_limit"] == RECURSION_LIMIT == 25


def test_trace_records_every_node_and_csv(graph, tmp_path):
    result, _ = run_quote(
        graph,
        {"segment": "SMB", "items": [{"product_id": "CRM-CORE", "quantity": 20}],
         "requested_discount_pct": 5.0},
        thread_id="t-trace",
    )
    nodes = {record["node"] for record in result["trace"]}
    assert {"intake", "retrieve_rules", "agent", "route", "explain"} <= nodes
    assert result["usage"]["cost_usd"] == 0.0  # offline mode spends nothing

    csv_path = write_trace_csv(tmp_path / "traces.csv", result)
    rows = list(csv.DictReader(csv_path.open()))
    assert rows[-1]["node"] == "__run_total__"
    assert rows[-1]["run_id"] == result["run_id"]
