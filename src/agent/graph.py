"""The CPQ Pricing Guidance graph.

Explicit ``StateGraph`` (no prebuilt agent constructor): deterministic
pipeline nodes handle intake, retrieval, routing, approval, and the final
explanation, while a model node + ``ToolNode`` loop (``tools_condition``)
gathers tool evidence in between. Human approval uses LangGraph's
``interrupt()`` so a paused run can be resumed later — including after a
process restart, thanks to the SQLite checkpointer.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from agent.data import retrieve_rules
from agent.model import SYSTEM_PROMPT, fake_planner_step, get_chat_model, parse_request_live
from agent.state import QuoteState
from agent.tools import TOOLS, compute_pricing
from agent.tracing import estimate_cost_usd, traced, usage_from_messages

RECURSION_LIMIT = 25
_SEGMENTS = ["Public Sector", "Mid-Market", "Enterprise", "SMB"]


# ---------------------------------------------------------------------------
# Intake helpers
# ---------------------------------------------------------------------------

def _parse_request_text_offline(text: str) -> dict:
    """Small deterministic parser for demo text (live mode uses structured output)."""
    segment = "SMB"
    for candidate in _SEGMENTS:
        if candidate.lower() in text.lower():
            segment = candidate
            break

    discount_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*discount", text, re.IGNORECASE)
    discount = float(discount_match.group(1)) if discount_match else 0.0

    items = []
    for product_id, qty in re.findall(r"\b([A-Z]{3,}-[A-Z]+)\b\s*[x×]\s*(\d+)", text):
        items.append({"product_id": product_id, "quantity": int(qty)})
    if not items:
        for product_id in re.findall(r"\b([A-Z]{3,}-[A-Z]+)\b", text):
            items.append({"product_id": product_id, "quantity": 1})

    return {"segment": segment, "items": items, "requested_discount_pct": discount}


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

@traced("intake")
def intake(state: QuoteState) -> dict:
    """Normalize the request into segment + line items + requested discount."""
    if state.get("items"):
        segment = state.get("segment", "SMB")
        items = [
            {"product_id": str(i["product_id"]).upper(), "quantity": int(i["quantity"])}
            for i in state["items"]
        ]
        discount = float(state.get("requested_discount_pct", 0.0))
    else:
        text = state.get("request_text", "")
        parsed = parse_request_live(text) or _parse_request_text_offline(text)
        segment = parsed["segment"]
        items = [
            {"product_id": str(i["product_id"]).upper(), "quantity": int(i["quantity"])}
            for i in parsed["items"]
        ]
        discount = float(parsed["requested_discount_pct"])

    summary = (
        f"Quote request: segment={segment}, items={items}, "
        f"requested_discount_pct={discount}."
    )
    return {
        "segment": segment,
        "items": items,
        "requested_discount_pct": discount,
        "messages": [HumanMessage(content=summary)],
        "run_id": state.get("run_id") or uuid.uuid4().hex[:12],
    }


@traced("retrieve_rules")
def retrieve_rules_node(state: QuoteState) -> dict:
    """Retrieve the rules that govern this quote (grounding + citations)."""
    rules = retrieve_rules(
        [item["product_id"] for item in state.get("items", [])],
        state.get("segment", ""),
    )
    return {"retrieved_rules": rules}


@traced("agent")
def agent(state: QuoteState) -> dict:
    """Model node: gather evidence via tools (live model or offline planner)."""
    model = get_chat_model()
    if model is None:
        return {"messages": [fake_planner_step(state)]}
    response = model.invoke([SystemMessage(content=SYSTEM_PROMPT), *state.get("messages", [])])
    return {"messages": [response]}


def _evidence_from_messages(messages: list) -> tuple[dict | None, dict | None]:
    validation = None
    band = None
    for message in messages:
        if isinstance(message, ToolMessage):
            try:
                payload = json.loads(message.content)
            except (TypeError, json.JSONDecodeError):
                continue
            if message.name == "validate_configuration":
                validation = payload
            elif message.name == "check_discount_band":
                band = payload
    return validation, band


@traced("route")
def route(state: QuoteState) -> dict:
    """Assess tool evidence and decide whether human review is required.

    Guardrails enforced here, in code (not by the model):
    * any configuration violation → human review, and the quote can never
      be finalized as valid (see ``explain``);
    * any out-of-band discount → human review before finalizing.
    """
    validation, band = _evidence_from_messages(state.get("messages", []))
    discount = float(state.get("requested_discount_pct", 0.0))
    pricing = compute_pricing(state.get("items", []), discount)

    reasons: list[str] = []
    if validation is None or not validation.get("valid", False):
        violations = (validation or {}).get("violations", [])
        if violations:
            for violation in violations:
                reasons.append(
                    f"Invalid configuration [{violation['rule_id']}]: {violation['message']}"
                )
        else:
            reasons.append("Configuration validation evidence is missing.")
    if band is None or not band.get("in_band", False):
        if band and band.get("found"):
            reasons.append(
                f"Discount {discount}% is outside the {band['segment']} band "
                f"(max {band['effective_max_pct']}%) [{band['rule_id']}]."
            )
        else:
            reasons.append("Discount band evidence is missing or segment unknown.")

    return {
        "validation": validation,
        "band": band,
        "pricing": pricing,
        "needs_review": len(reasons) > 0,
        "review_reasons": reasons,
    }


def _route_after_assessment(state: QuoteState) -> str:
    return "human_review" if state.get("needs_review") else "explain"


@traced("human_review")
def human_review(state: QuoteState) -> dict:
    """Pause for a human decision via interrupt(); resume with Command(resume=...).

    Expected resume payload::

        {"decision": "approve" | "reject" | "override",
         "discount_pct": float (override only),
         "reviewer": str, "note": str}
    """
    payload = {
        "type": "pricing_review",
        "reasons": state.get("review_reasons", []),
        "segment": state.get("segment"),
        "items": state.get("items"),
        "requested_discount_pct": state.get("requested_discount_pct"),
        "validation": state.get("validation"),
        "band": state.get("band"),
        "pricing": state.get("pricing"),
        "instructions": (
            "Resume with {'decision': 'approve'|'reject'|'override', "
            "'discount_pct': <override percent>, 'reviewer': <name>, 'note': <text>}."
        ),
    }
    decision = interrupt(payload)
    if not isinstance(decision, dict):
        decision = {"decision": str(decision)}
    approval = {
        "decision": str(decision.get("decision", "reject")).lower(),
        "discount_pct": decision.get("discount_pct"),
        "reviewer": decision.get("reviewer", "unknown"),
        "note": decision.get("note", ""),
    }
    return {"approval": approval}


def _fmt_money(amount: float) -> str:
    return f"${amount:,.2f}"


@traced("explain")
def explain(state: QuoteState) -> dict:
    """Compose final guidance: price math, rule citations, approval record."""
    validation = state.get("validation") or {}
    band = state.get("band") or {}
    approval = state.get("approval")
    violations = validation.get("violations", [])

    discount = float(state.get("requested_discount_pct", 0.0))
    if approval and approval["decision"] == "override" and approval.get("discount_pct") is not None:
        discount = float(approval["discount_pct"])

    pricing = compute_pricing(state.get("items", []), discount)

    # Status resolution. Guardrail: an invalid configuration is never
    # finalized as quotable, even if a reviewer clicks "approve".
    if approval and approval["decision"] == "reject":
        status = "rejected"
    elif violations:
        status = "needs_fix"
    elif approval and approval["decision"] == "override":
        status = "approved_with_override"
    elif approval:
        status = "approved_after_review"
    else:
        status = "approved"

    citations: list[str] = []
    citations.extend(validation.get("citations", []))
    citations.extend(band.get("citations", []))
    rule_text = {r["rule_id"]: r["text"] for r in state.get("retrieved_rules", [])}

    lines: list[str] = []
    headline = {
        "approved": "Quote approved within standard authority.",
        "approved_after_review": "Quote approved after human review.",
        "approved_with_override": "Quote approved with a reviewer-set discount override.",
        "rejected": "Quote rejected at human review.",
        "needs_fix": "Quote cannot be finalized: the configuration is invalid and must be fixed.",
    }[status]
    lines.append(headline)
    lines.append(
        f"Segment: {state.get('segment')} | Discount applied: {discount}% "
        f"(requested {float(state.get('requested_discount_pct', 0.0))}%)."
    )
    lines.append("")
    lines.append("Price math (list):")
    for line in pricing["lines"]:
        lines.append(
            f"- {line['product_id']} ({line['name']}): {line['quantity']} × "
            f"{_fmt_money(line['unit_price'])} = {_fmt_money(line['extended_list'])}"
        )
    lines.append(f"List total: {_fmt_money(pricing['list_total'])}")
    lines.append(f"Discount ({discount}%): −{_fmt_money(pricing['discount_amount'])}")
    lines.append(f"Net total: {_fmt_money(pricing['net_total'])}")

    if violations:
        lines.append("")
        lines.append("Configuration violations:")
        for violation in violations:
            lines.append(f"- [{violation['rule_id']}] {violation['message']}")

    if band.get("found"):
        lines.append("")
        lines.append(
            f"Discount band: {band['segment']} authority is {band['band_min_pct']}–"
            f"{band['effective_max_pct']}% (base max {band['band_max_pct']}%"
            + (f" + {band['volume_extension_pct']}% volume extension" if band.get("volume_extension_pct") else "")
            + f"); requested {band['requested_discount_pct']}% → "
            + ("in band." if band.get("in_band") else "OUT OF BAND.")
        )

    if approval:
        lines.append("")
        lines.append(
            f"Approval record: decision={approval['decision']}, "
            f"reviewer={approval['reviewer']}"
            + (f", override discount={approval['discount_pct']}%" if approval.get("discount_pct") is not None else "")
            + (f", note: {approval['note']}" if approval.get("note") else "")
        )

    cited = sorted(set(citations))
    if cited:
        lines.append("")
        lines.append("Rule citations:")
        for rule_id in cited:
            text = rule_text.get(rule_id, "")
            lines.append(f"- [{rule_id}] {text}".rstrip())

    usage = usage_from_messages(state.get("messages", []))
    model_name = os.environ.get("CPQ_MODEL", "gpt-4o-mini") if os.environ.get("OPENAI_API_KEY") else "offline-deterministic"
    usage = {
        **usage,
        "model": model_name,
        "cost_usd": estimate_cost_usd(model_name, usage["input_tokens"], usage["output_tokens"]),
    }

    return {"status": status, "guidance": "\n".join(lines), "pricing": pricing, "usage": usage}


# ---------------------------------------------------------------------------
# Graph assembly + run helpers
# ---------------------------------------------------------------------------

def build_graph(checkpointer=None):
    """Assemble the StateGraph explicitly (no prebuilt agent constructor)."""
    builder = StateGraph(QuoteState)
    builder.add_node("intake", intake)
    builder.add_node("retrieve_rules", retrieve_rules_node)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("route", route)
    builder.add_node("human_review", human_review)
    builder.add_node("explain", explain)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "retrieve_rules")
    builder.add_edge("retrieve_rules", "agent")
    # Tool-calling loop: agent ⇄ tools until the model stops calling tools.
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "route"})
    builder.add_edge("tools", "agent")
    # Guardrail routing: review when invalid or out-of-band.
    builder.add_conditional_edges(
        "route", _route_after_assessment, {"human_review": "human_review", "explain": "explain"}
    )
    builder.add_edge("human_review", "explain")
    builder.add_edge("explain", END)

    return builder.compile(checkpointer=checkpointer)


def sqlite_checkpointer(db_path: str) -> SqliteSaver:
    """SQLite checkpointer so interrupted runs survive process restarts."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


def run_config(thread_id: str) -> dict:
    """Invoke config: checkpoint thread + hard recursion cap on every run."""
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}


def run_quote(graph, request: dict, thread_id: str | None = None) -> tuple[dict, dict]:
    """Run one quote request. Returns (result, config).

    If the run pauses for human review, ``result`` contains
    ``"__interrupt__"``; resume with :func:`resume_quote`.
    """
    thread_id = thread_id or uuid.uuid4().hex[:12]
    config = run_config(thread_id)
    result = graph.invoke(request, config)
    return result, config


def resume_quote(graph, config: dict, decision: dict) -> dict:
    """Resume an interrupted run with a reviewer decision."""
    return graph.invoke(Command(resume=decision), config)


def interrupt_payload(result: dict) -> dict | None:
    """Extract the interrupt payload from an invoke result, if paused."""
    interrupts = result.get("__interrupt__") or []
    if not interrupts:
        return None
    first = interrupts[0]
    return getattr(first, "value", first)
