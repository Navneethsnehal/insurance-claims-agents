"""Estimate indemnity and the case reserve from a coverage decision.

The form pays the lesser of the covered basis, the policy limit, and any
stated vehicle actual cash value, then subtracts the deductible. The result
is never negative. A deductible that consumes the payable amount pays
nothing. A negative deductible, limit, or basis is treated as zero so a bad
number cannot increase the check. A negative actual cash value is ignored;
only a stated non-negative value caps the payment. Liability and homeowners
losses are not actual-cash-value settlements.

Amounts are settled to the cent with half-up rounding before arithmetic.

The reserve equals indemnity when coverage confidence is at least 0.8.
Below that we load the reserve by 15 percent so a weak file is not reserved
at a point estimate. The load cannot exceed the most the policy can pay.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from claims_agents.money import cents, non_negative_cents, to_cents

_CENT = Decimal("0.01")
_LOAD = Decimal("1.15")
_CONFIDENT = Decimal("0.8")


def _confidence(coverage: dict[str, Any]) -> Decimal:
    raw = coverage.get("confidence") or 0
    try:
        number = Decimal(str(raw))
    except InvalidOperation:
        return Decimal(0)
    if not number.is_finite() or number < 0:
        return Decimal(0)
    return number


def _vehicle_acv(claim: dict[str, Any]) -> Decimal | None:
    """Actual cash value cap, or None when this loss is not settled that way."""
    raw = claim.get("vehicle_acv")
    if raw is None:
        return None
    if str(claim.get("product") or "") == "homeowners":
        return None
    if str(claim.get("loss_type") or "") == "liability":
        return None
    stated = to_cents(raw)
    if stated < 0:
        return None
    return stated


def estimate_payout(claim: dict[str, Any], coverage: dict[str, Any]) -> dict[str, Any]:
    deductible = non_negative_cents(claim["deductible"])
    limit = non_negative_cents(claim["limit"])
    outcome = str(coverage["outcome"])
    if outcome == "excluded":
        basis = Decimal(0)
        acv = None
        indemnity = Decimal(0)
    else:
        basis = non_negative_cents(coverage["covered_basis"])
        acv = _vehicle_acv(claim)
        payable = min(basis, limit)
        if acv is not None:
            payable = min(payable, acv)
        indemnity = max(Decimal(0), payable - deductible)

    if _confidence(coverage) >= _CONFIDENT:
        reserve = indemnity
    else:
        reserve = (indemnity * _LOAD).quantize(_CENT, rounding=ROUND_HALF_UP)
    ceiling_base = limit if acv is None else min(limit, acv)
    ceiling = max(Decimal(0), ceiling_base - deductible)
    reserve = min(reserve, ceiling)

    indemnity_out = cents(indemnity)
    reserve_out = cents(reserve)
    deductible_out = cents(deductible)
    limit_out = cents(limit)
    basis_out = cents(basis)
    acv_note = f", acv {cents(acv):.2f}" if acv is not None else ""
    rationale = (
        f"{outcome} loss, basis {basis_out:.2f}, deductible {deductible_out:.2f}, "
        f"limit {limit_out:.2f}{acv_note}, indemnity {indemnity_out:.2f}, "
        f"reserve {reserve_out:.2f}."
    )
    return {
        "indemnity": indemnity_out,
        "reserve": reserve_out,
        "deductible": deductible_out,
        "limit": limit_out,
        "covered_basis": basis_out,
        "rationale": rationale,
    }
