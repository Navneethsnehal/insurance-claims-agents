"""Edge cases for indemnity and case reserve.

The golden book never puts the repair estimate above actual cash value, and
its deductibles are smaller than both the loss and the limit. These cases
cover the amounts the book does not reach.
"""

from decimal import Decimal

import pytest

from claims_agents.payout.estimator import estimate_payout


def _cents(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"))


def _estimate(
    *,
    basis: object = 2_000,
    deductible: object = 500,
    limit: object = 50_000,
    confidence: object = 0.92,
    outcome: str = "covered",
    vehicle_acv: object | None = None,
    loss_type: str | None = None,
    product: str | None = None,
    include_basis: bool = True,
) -> dict[str, object]:
    claim: dict[str, object] = {"deductible": deductible, "limit": limit}
    if vehicle_acv is not None:
        claim["vehicle_acv"] = vehicle_acv
    if loss_type is not None:
        claim["loss_type"] = loss_type
    if product is not None:
        claim["product"] = product
    coverage: dict[str, object] = {"outcome": outcome, "confidence": confidence}
    if include_basis:
        coverage["covered_basis"] = basis
    return estimate_payout(claim, coverage)


def test_deductible_above_the_loss_pays_nothing() -> None:
    estimate = _estimate(basis=400, deductible=500)
    assert estimate["indemnity"] == 0
    assert estimate["reserve"] == 0
    assert estimate["covered_basis"] == 400

    zero_loss = _estimate(basis=0, deductible=0)
    assert zero_loss["indemnity"] == 0

    zero_limit = _estimate(basis=5_000, deductible=0, limit=0)
    assert zero_limit["indemnity"] == 0


def test_limit_is_applied_before_the_deductible() -> None:
    # LIM-TERMS pays limit minus deductible, not the full limit, on a total loss.
    estimate = _estimate(basis=80_000, deductible=500, limit=50_000)
    assert estimate["indemnity"] == 49_500
    assert estimate["reserve"] == 49_500

    consumed = _estimate(basis=100_000, deductible=5_000, limit=1_000)
    assert consumed["indemnity"] == 0
    assert consumed["reserve"] == 0


def test_partial_loss_keeps_a_higher_actual_cash_value() -> None:
    estimate = _estimate(
        basis=6_500,
        deductible=500,
        vehicle_acv=22_000,
        loss_type="collision",
        product="personal_auto",
        outcome="partial",
        confidence=0.86,
    )
    assert estimate["indemnity"] == 6_000
    assert estimate["reserve"] == 6_000
    assert "acv 22000.00" in str(estimate["rationale"])


def test_actual_cash_value_caps_a_repair_above_the_vehicle() -> None:
    estimate = _estimate(
        basis=30_000,
        deductible=500,
        limit=50_000,
        vehicle_acv=12_000,
        loss_type="collision",
        product="personal_auto",
        confidence=0.5,
    )
    assert estimate["indemnity"] == 11_500
    # 11_500 * 1.15 is 13_225, which is more than ACV minus the deductible.
    assert estimate["reserve"] == 11_500
    assert "acv 12000.00" in str(estimate["rationale"])


def test_actual_cash_value_above_the_limit_does_not_raise_the_payment() -> None:
    estimate = _estimate(
        basis=60_000,
        deductible=500,
        limit=50_000,
        vehicle_acv=90_000,
        loss_type="collision",
        product="personal_auto",
    )
    assert estimate["indemnity"] == 49_500


def test_liability_and_homeowners_ignore_vehicle_acv() -> None:
    liability = _estimate(
        basis=20_000,
        deductible=0,
        vehicle_acv=8_000,
        loss_type="liability",
        product="personal_auto",
    )
    assert liability["indemnity"] == 20_000
    assert "acv" not in str(liability["rationale"])

    dwelling = _estimate(
        basis=12_000,
        deductible=1_000,
        limit=350_000,
        vehicle_acv=5_000,
        loss_type="water",
        product="homeowners",
    )
    assert dwelling["indemnity"] == 11_000
    assert "acv" not in str(dwelling["rationale"])


def test_negative_amounts_cannot_increase_the_payment() -> None:
    waived = _estimate(basis=2_000, deductible=-500)
    assert waived["indemnity"] == 2_000
    assert waived["deductible"] == 0

    negative_basis = _estimate(basis=-1_000, deductible=500)
    assert negative_basis["indemnity"] == 0
    assert negative_basis["covered_basis"] == 0

    negative_limit = _estimate(basis=5_000, deductible=0, limit=-1)
    assert negative_limit["indemnity"] == 0

    # A negative cash value is not a cap. Zero is a stated value and pays nothing.
    ignored = _estimate(
        basis=2_000,
        deductible=500,
        vehicle_acv=-5,
        loss_type="collision",
        product="personal_auto",
    )
    assert ignored["indemnity"] == 1_500
    worthless = _estimate(
        basis=2_000,
        deductible=500,
        vehicle_acv=0,
        loss_type="collision",
        product="personal_auto",
    )
    assert worthless["indemnity"] == 0
    assert worthless["reserve"] == 0


def test_low_confidence_reserve_stays_inside_the_policy_maximum() -> None:
    under_the_cap = _estimate(basis=10_000, deductible=500, limit=50_000, confidence=0.5)
    assert under_the_cap["indemnity"] == 9_500
    assert under_the_cap["reserve"] == 10_925

    at_the_limit = _estimate(basis=40_000, deductible=500, limit=10_000, confidence=0.79)
    assert at_the_limit["indemnity"] == 9_500
    assert at_the_limit["reserve"] == 9_500

    missing_confidence = estimate_payout(
        {"deductible": 500, "limit": 50_000},
        {"outcome": "covered", "covered_basis": 2_000},
    )
    assert missing_confidence["indemnity"] == 1_500
    assert missing_confidence["reserve"] == 1_725


def test_confidence_at_the_threshold_does_not_load_the_reserve() -> None:
    estimate = _estimate(basis=2_000, deductible=500, confidence=0.8)
    assert estimate["indemnity"] == 1_500
    assert estimate["reserve"] == 1_500


def test_money_rounds_half_up_to_the_cent() -> None:
    # float round(3.675 - 1, 2) is 2.67. The cent is 2.68.
    estimate = _estimate(
        basis="3.675",
        deductible=Decimal("1.00"),
        limit=Decimal("100"),
        confidence=0.95,
    )
    assert _cents(float(estimate["indemnity"])) == Decimal("2.68")
    assert _cents(float(estimate["covered_basis"])) == Decimal("3.68")
    assert _cents(float(estimate["reserve"])) == Decimal("2.68")

    loaded = _estimate(basis="10.10", deductible="0", limit="1000", confidence=0.5)
    assert _cents(float(loaded["indemnity"])) == Decimal("10.10")
    assert _cents(float(loaded["reserve"])) == Decimal("11.62")


def test_excluded_loss_pays_nothing_regardless_of_basis() -> None:
    estimate = _estimate(
        basis=30_000,
        deductible=500,
        vehicle_acv=1_000,
        loss_type="collision",
        product="personal_auto",
        outcome="excluded",
        confidence=0.2,
        include_basis=False,
    )
    assert estimate["indemnity"] == 0
    assert estimate["reserve"] == 0
    assert estimate["covered_basis"] == 0


def test_unusable_confidence_loads_the_reserve() -> None:
    missing = _estimate(basis=2_000, deductible=500, confidence="n/a")
    assert missing["indemnity"] == 1_500
    assert missing["reserve"] == 1_725
    negative = _estimate(basis=2_000, deductible=500, confidence=-1)
    assert negative["reserve"] == 1_725
    not_a_number = _estimate(basis=2_000, deductible=500, confidence=float("nan"))
    assert not_a_number["reserve"] == 1_725


def test_non_finite_amounts_are_rejected() -> None:
    with pytest.raises(ValueError, match="invalid amount"):
        _estimate(basis=float("nan"))
    with pytest.raises(ValueError, match="invalid amount"):
        _estimate(limit=float("inf"))
    with pytest.raises(ValueError, match="invalid amount"):
        _estimate(deductible="not-a-number")
    with pytest.raises(ValueError, match="invalid amount"):
        _estimate(vehicle_acv=True, loss_type="collision", product="personal_auto")
    with pytest.raises(ValueError, match="invalid amount"):
        _estimate(deductible=[500])
