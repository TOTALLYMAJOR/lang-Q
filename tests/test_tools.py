"""Unit tests for the deterministic CPQ tool logic."""

from agent.tools import (
    check_discount_band_logic,
    compute_pricing,
    lookup_price_logic,
    validate_configuration_logic,
)


def test_valid_configuration_passes():
    result = validate_configuration_logic(
        [{"product_id": "CRM-CORE", "quantity": 20}, {"product_id": "CRM-ANALYTICS", "quantity": 20}]
    )
    assert result["valid"] is True
    assert result["violations"] == []


def test_requires_rule_catches_missing_dependency():
    result = validate_configuration_logic([{"product_id": "BILL-ADV", "quantity": 1}])
    assert result["valid"] is False
    assert result["violations"][0]["rule_id"] == "R-COMPAT-01"


def test_excludes_rule_catches_mutual_exclusion():
    result = validate_configuration_logic(
        [{"product_id": "SUPPORT-BASIC", "quantity": 1}, {"product_id": "SUPPORT-PREM", "quantity": 1}]
    )
    assert result["valid"] is False
    assert "R-COMPAT-04" in result["citations"]


def test_unknown_sku_is_a_violation():
    result = validate_configuration_logic([{"product_id": "NOPE-404", "quantity": 1}])
    assert result["valid"] is False
    assert "R-CATALOG-01" in result["citations"]


def test_minimum_quantity_enforced():
    result = validate_configuration_logic([{"product_id": "CRM-CORE", "quantity": 9}])
    assert result["valid"] is False
    assert "R-QTY-01" in result["citations"]


def test_lookup_price_math():
    priced = lookup_price_logic("CRM-CORE", 25)
    assert priced["found"] is True
    assert priced["unit_price"] == 1200.0
    assert priced["extended_list"] == 30000.0


def test_lookup_price_unknown():
    priced = lookup_price_logic("NOPE-404", 1)
    assert priced["found"] is False
    assert priced["rule_id"] == "R-CATALOG-01"


def test_band_boundaries():
    assert check_discount_band_logic("SMB", 10.0, 50_000)["in_band"] is True
    assert check_discount_band_logic("SMB", 10.5, 50_000)["in_band"] is False
    assert check_discount_band_logic("Enterprise", 20.0, 50_000)["in_band"] is True
    assert check_discount_band_logic("Public Sector", 8.0, 50_000)["in_band"] is True


def test_volume_extension():
    band = check_discount_band_logic("Enterprise", 24.0, 120_000)
    assert band["volume_extension_pct"] == 5.0
    assert band["effective_max_pct"] == 25.0
    assert band["in_band"] is True
    assert "R-VOL-01" in band["citations"]
    # Threshold is strict: exactly $100k earns no extension.
    assert check_discount_band_logic("Enterprise", 24.0, 100_000)["in_band"] is False


def test_unknown_segment():
    band = check_discount_band_logic("Martian", 5.0, 10_000)
    assert band["found"] is False
    assert band["in_band"] is False


def test_compute_pricing_math():
    pricing = compute_pricing(
        [{"product_id": "CRM-CORE", "quantity": 10}, {"product_id": "BILL-STD", "quantity": 1}], 10.0
    )
    assert pricing["list_total"] == 21000.0
    assert pricing["discount_amount"] == 2100.0
    assert pricing["net_total"] == 18900.0
