"""Pluggable model layer.

Two modes, one graph:

* **Offline (default, $0):** a deterministic planner drives the tool-calling
  loop. It emits the same ``AIMessage`` tool calls a chat model would, in a
  fixed evidence-gathering order (validate → price each line → band check),
  so the full graph, tests, and evals run with no API key and no spend.
* **Live (``OPENAI_API_KEY`` set):** ``langchain-openai`` chat model bound to
  the same tools, plus structured-output intake parsing. Token usage is read
  from the model's ``usage_metadata`` for cost tracing.

The graph never knows which mode it is in; only this module does.
"""

from __future__ import annotations

import json
import os
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from agent.tools import TOOLS

SYSTEM_PROMPT = """You are a CPQ pricing-guidance agent. For every quote request you must
gather evidence with tools, in this order:
1. Call validate_configuration once with all line items.
2. Call lookup_price once per line item.
3. Call check_discount_band with the segment, requested discount, and the
   list total you computed from the lookup_price results.
Then stop calling tools and reply with a one-sentence evidence summary.
Never invent prices, discounts, or rule outcomes — report only what the
tools returned."""


class QuoteLine(BaseModel):
    product_id: str = Field(description="Catalog SKU, e.g. CRM-CORE")
    quantity: int = Field(description="Units requested")


class QuoteRequest(BaseModel):
    """Structured intake schema (used with the live model's structured output)."""

    segment: str = Field(description="SMB, Mid-Market, Enterprise, or Public Sector")
    items: list[QuoteLine]
    requested_discount_pct: float = Field(description="Discount percent off list being requested")


def live_model_configured() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def get_chat_model():
    """Return a tool-bound chat model, or None for offline deterministic mode."""
    if not live_model_configured():
        return None
    from langchain_openai import ChatOpenAI

    model_name = os.environ.get("CPQ_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, temperature=0).bind_tools(TOOLS)


def parse_request_live(request_text: str) -> dict | None:
    """Parse free text into a QuoteRequest via structured outputs (live mode)."""
    if not live_model_configured():
        return None
    from langchain_openai import ChatOpenAI

    model_name = os.environ.get("CPQ_MODEL", "gpt-4o-mini")
    structured = ChatOpenAI(model=model_name, temperature=0).with_structured_output(QuoteRequest)
    parsed: QuoteRequest = structured.invoke(
        [
            SystemMessage(content="Extract the quote request fields exactly as stated."),
            HumanMessage(content=request_text),
        ]
    )
    return {
        "segment": parsed.segment,
        "items": [line.model_dump() for line in parsed.items],
        "requested_discount_pct": parsed.requested_discount_pct,
    }


# ---------------------------------------------------------------------------
# Deterministic offline planner
# ---------------------------------------------------------------------------

def _tool_call(name: str, args: dict) -> dict:
    return {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}


def _tool_results(messages: list) -> dict[str, list[dict]]:
    """Collect parsed ToolMessage payloads grouped by tool name."""
    results: dict[str, list[dict]] = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            try:
                payload = json.loads(message.content)
            except (TypeError, json.JSONDecodeError):
                payload = {}
            results.setdefault(message.name or "", []).append(payload)
    return results


def fake_planner_step(state: dict) -> AIMessage:
    """One deterministic step of the tool-calling loop.

    Mirrors the system prompt's evidence order. When all evidence is in,
    returns a plain AIMessage (no tool calls), which ``tools_condition``
    routes onward to the route node.
    """
    messages = state.get("messages", [])
    results = _tool_results(messages)
    items = state.get("items", [])
    segment = state.get("segment", "")
    discount = float(state.get("requested_discount_pct", 0.0))

    if "validate_configuration" not in results:
        return AIMessage(
            content="Validating the configuration against CPQ rules.",
            tool_calls=[_tool_call("validate_configuration", {"items_json": json.dumps(items)})],
        )

    priced = results.get("lookup_price", [])
    if len(priced) < len(items):
        next_item = items[len(priced)]
        return AIMessage(
            content=f"Pricing {next_item['product_id']}.",
            tool_calls=[
                _tool_call(
                    "lookup_price",
                    {"product_id": next_item["product_id"], "quantity": int(next_item["quantity"])},
                )
            ],
        )

    if "check_discount_band" not in results:
        list_total = sum(float(p.get("extended_list", 0.0)) for p in priced if p.get("found"))
        return AIMessage(
            content="Checking the requested discount against the segment band.",
            tool_calls=[
                _tool_call(
                    "check_discount_band",
                    {
                        "segment": segment,
                        "requested_discount_pct": discount,
                        "list_total": list_total,
                    },
                )
            ],
        )

    validation = results["validate_configuration"][0]
    band = results["check_discount_band"][0]
    summary = (
        f"Evidence complete: configuration valid={validation.get('valid')}, "
        f"discount in_band={band.get('in_band')} "
        f"(effective max {band.get('effective_max_pct')}%)."
    )
    return AIMessage(content=summary)
