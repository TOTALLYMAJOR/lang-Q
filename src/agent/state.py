"""Graph state definition."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class QuoteState(TypedDict, total=False):
    """Typed state threaded through every node of the pricing graph."""

    # Conversation / tool-calling channel (ToolNode + tools_condition read this).
    messages: Annotated[list, add_messages]

    # Intake output.
    request_text: str
    segment: str
    items: list[dict]  # [{"product_id": str, "quantity": int}]
    requested_discount_pct: float

    # Retrieval output (rule dicts with rule_id + text, used for citations).
    retrieved_rules: list[dict]

    # Tool evidence, parsed out of ToolMessages by the route node.
    validation: dict | None
    band: dict | None
    pricing: dict | None

    # Routing / human-in-the-loop.
    needs_review: bool
    review_reasons: list[str]
    approval: dict | None  # {decision, reviewer, note, discount_pct}

    # Final output.
    status: str  # approved | approved_after_review | approved_with_override | rejected | needs_fix
    guidance: str

    # Observability.
    run_id: str
    trace: Annotated[list, operator.add]  # per-node latency records
    usage: dict  # {input_tokens, output_tokens, cost_usd, model}
