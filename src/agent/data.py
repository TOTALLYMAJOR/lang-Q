"""Synthetic CPQ catalog access.

All data in ``catalog.json`` is fictional and exists only so the agent has a
deterministic rule set to retrieve, validate against, and cite. No real
employer or customer data is used anywhere in this project.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_CATALOG_PATH = Path(__file__).with_name("catalog.json")


@lru_cache(maxsize=1)
def load_catalog() -> dict:
    """Load and cache the synthetic catalog."""
    return json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


def products_by_id() -> dict[str, dict]:
    return {p["product_id"]: p for p in load_catalog()["products"]}


def compatibility_rules() -> list[dict]:
    return load_catalog()["compatibility_rules"]


def discount_bands() -> list[dict]:
    return load_catalog()["discount_bands"]


def volume_rule() -> dict:
    return load_catalog()["volume_rule"]


def band_for_segment(segment: str) -> dict | None:
    for band in discount_bands():
        if band["segment"].lower() == segment.strip().lower():
            return band
    return None


def retrieve_rules(product_ids: list[str], segment: str) -> list[dict]:
    """Keyword/rule retrieval over the in-repo rules doc set.

    This is a deliberately small, transparent retriever: it returns every
    compatibility rule touching a quoted product, the global quantity and
    catalog rules, the segment's discount-band rule, and the volume rule.
    Each returned rule carries its ``rule_id`` so downstream guidance can
    cite it. A production system would swap this for vector/lexical search
    over a larger corpus; the citation contract stays the same.
    """
    wanted = {pid.upper() for pid in product_ids}
    retrieved: list[dict] = []

    for rule in compatibility_rules():
        product = rule.get("product", "*")
        if product == "*" or product in wanted or rule.get("requires") in wanted or rule.get("excludes") in wanted:
            retrieved.append(
                {"rule_id": rule["rule_id"], "kind": rule["kind"], "text": rule["text"]}
            )

    band = band_for_segment(segment)
    if band is not None:
        retrieved.append(
            {"rule_id": band["rule_id"], "kind": "discount_band", "text": band["text"]}
        )

    vol = volume_rule()
    retrieved.append({"rule_id": vol["rule_id"], "kind": "volume", "text": vol["text"]})

    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[dict] = []
    for rule in retrieved:
        if rule["rule_id"] not in seen:
            seen.add(rule["rule_id"])
            unique.append(rule)
    return unique
