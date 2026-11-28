"""Currency settled to the cent.

``round(x, 2)`` is bankers' rounding on a binary float, so 2.675 becomes 2.67.
Claim amounts use half-up instead, and the same rule in intake and in payout.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

_CENT = Decimal("0.01")


def parse_amount(raw: object) -> Decimal:
    """Parse a currency value. Booleans and non-finite numbers are rejected."""
    if isinstance(raw, bool) or not isinstance(raw, (Decimal, int, float, str)):
        raise ValueError(f"invalid amount: {raw!r}")
    try:
        if isinstance(raw, Decimal):
            number = raw
        elif isinstance(raw, int):
            number = Decimal(raw)
        elif isinstance(raw, float):
            number = Decimal(str(raw))
        else:
            number = Decimal(raw.strip())
    except InvalidOperation as exc:
        raise ValueError(f"invalid amount: {raw!r}") from exc
    if not number.is_finite():
        raise ValueError(f"invalid amount: {raw!r}")
    return number


def to_cents(raw: object) -> Decimal:
    """Half-up to the cent. The sign is preserved."""
    return parse_amount(raw).quantize(_CENT, rounding=ROUND_HALF_UP)


def cents(raw: object) -> float:
    """``to_cents`` as a float for records that are stored in JSON."""
    return float(to_cents(raw))


def non_negative_cents(raw: object) -> Decimal:
    """Half-up to the cent, and treat a negative amount as zero."""
    return max(Decimal(0), to_cents(raw))
