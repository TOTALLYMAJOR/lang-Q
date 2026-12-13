"""CPQ tools the agent can call.

Design note: the model *gathers evidence* through these tools, but money
math and rule enforcement live in deterministic code. Every tool returns
JSON with the rule IDs it applied, so the final guidance can cite its
sources instead of asserting them.
"""

from __future__ import annotations

import json

from langchain_core.tools import tool

from agent.data import band_for_segment, compatibility_rules, products_by_id, volume_rule


# ---------------------------------------------------------------------------
# Pure logic (unit-testable without the graph)
# ---------------------------------------------------------------------------

def validate_configuration_logic(items: list[dict]) -> dict:
    """Check a configuration against the compatibility rule set.

    ``items`` is a list of ``{"product_id": str, "quantity": int}`` dicts.
    Returns ``{"valid": bool, "violations": [...], "citations": [...]}``.
    """
    catalog = products_by_id()
    quoted = {item["product_id"].upper(): int(item["quantity"]) for item in items}
    violations: list[dict] = []
    citations: list[str] = []

    for product_id, quantity in quoted.items():
        product = catalog.get(product_id)
        if product is None:
            violations.append(
                {
                    "rule_id": "R-CATALOG-01",
                    "product_id": product_id,
                    "message": f"{product_id} is not in the current price book and cannot be quoted.",
                }
            )
            citations.append("R-CATALOG-01")
            continue
        if quantity < int(product["min_quantity"]):
            violations.append(
                {
                    "rule_id": "R-QTY-01",
                    "product_id": product_id,
                    "message": (
                        f"{product_id} requires a minimum quantity of "
                        f"{product['min_quantity']} (quoted {quantity})."
                    ),
                }
            )
            citations.append("R-QTY-01")

    for rule in compatibility_rules():
        product = rule.get("product", "*")
        if product == "*" or product not in quoted:
            continue
        if rule["kind"] == "requires" and rule["requires"] not in quoted:
            violations.append(
                {
                    "rule_id": rule["rule_id"],
                    "product_id": product,
                    "message": f"{product} requires {rule['requires']} on the same quote.",
                }
            )
            citations.append(rule["rule_id"])
        elif rule["kind"] == "excludes" and rule["excludes"] in quoted:
            violations.append(
                {
                    "rule_id": rule["rule_id"],
                    "product_id": product,
                    "message": f"{product} and {rule['excludes']} are mutually exclusive.",
                }
            )
            citations.append(rule["rule_id"])

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "citations": sorted(set(citations)),
    }


def lookup_price_logic(product_id: str, quantity: int) -> dict:
    """Return list pricing for one quote line."""
    product = products_by_id().get(product_id.upper())
    if product is None:
        return {
            "product_id": product_id.upper(),
            "found": False,
            "rule_id": "R-CATALOG-01",
            "message": f"{product_id} is not in the current price book.",
        }
    unit_price = float(product["list_price"])
    return {
        "product_id": product["product_id"],
        "name": product["name"],
        "found": True,
        "unit_price": unit_price,
        "quantity": int(quantity),
        "extended_list": round(unit_price * int(quantity), 2),
        "unit": product["unit"],
    }


def check_discount_band_logic(segment: str, requested_discount_pct: float, list_total: float) -> dict:
    """Check a requested discount against the segment band (+ volume rule)."""
    band = band_for_segment(segment)
    if band is None:
        return {
            "segment": segment,
            "found": False,
            "in_band": False,
            "message": f"Unknown customer segment: {segment}.",
        }

    vol = volume_rule()
    extension = float(vol["band_extension_pct"]) if list_total > float(vol["list_total_threshold"]) else 0.0
    effective_max = float(band["max_discount_pct"]) + extension
    in_band = float(band["min_discount_pct"]) <= float(requested_discount_pct) <= effective_max

    citations = [band["rule_id"]]
    if extension:
        citations.append(vol["rule_id"])

    return {
        "segment": band["segment"],
        "found": True,
        "requested_discount_pct": float(requested_discount_pct),
        "band_min_pct": float(band["min_discount_pct"]),
        "band_max_pct": float(band["max_discount_pct"]),
        "volume_extension_pct": extension,
        "effective_max_pct": effective_max,
        "in_band": in_band,
        "rule_id": band["rule_id"],
        "citations": citations,
    }


def compute_pricing(items: list[dict], discount_pct: float) -> dict:
    """Deterministic price math for a quote (never delegated to the model)."""
    lines = []
    list_total = 0.0
    for item in items:
        priced = lookup_price_logic(item["product_id"], int(item["quantity"]))
        if priced.get("found"):
            lines.append(priced)
            list_total += priced["extended_list"]
    discount_amount = round(list_total * float(discount_pct) / 100.0, 2)
    return {
        "lines": lines,
        "list_total": round(list_total, 2),
        "discount_pct": float(discount_pct),
        "discount_amount": discount_amount,
        "net_total": round(list_total - discount_amount, 2),
        "currency": "USD",
    }


# ---------------------------------------------------------------------------
# LangChain tools (what the model sees — docstrings are the tool contract)
# ---------------------------------------------------------------------------

@tool
def validate_configuration(items_json: str) -> str:
    """Validate a quote configuration against CPQ compatibility rules.

    Args:
        items_json: JSON array of line items, e.g.
            '[{"product_id": "CRM-CORE", "quantity": 25}]'.

    Returns:
        JSON with "valid" (bool), "violations" (each citing a rule_id), and
        "citations". Call this first for every quote request: an invalid
        configuration must never be priced as quotable.
    """
    items = json.loads(items_json)
    return json.dumps(validate_configuration_logic(items))


@tool
def lookup_price(product_id: str, quantity: int) -> str:
    """Look up list pricing for one product line.

    Args:
        product_id: Catalog SKU, e.g. "CRM-CORE".
        quantity: Number of units (users, orgs, or days depending on product).

    Returns:
        JSON with unit_price and extended_list, or found=false citing
        R-CATALOG-01 when the SKU is not in the price book.
    """
    return json.dumps(lookup_price_logic(product_id, quantity))


@tool
def check_discount_band(segment: str, requested_discount_pct: float, list_total: float) -> str:
    """Check whether a requested discount is inside the segment's authority band.

    Args:
        segment: Customer segment — SMB, Mid-Market, Enterprise, or Public Sector.
        requested_discount_pct: Discount percent off list being requested.
        list_total: Total list price of the quote (drives the volume extension).

    Returns:
        JSON with in_band, the band limits, any volume extension, and the
        rule_id citations. Out-of-band discounts require human approval.
    """
    return json.dumps(check_discount_band_logic(segment, requested_discount_pct, list_total))


TOOLS = [validate_configuration, lookup_price, check_discount_band]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
