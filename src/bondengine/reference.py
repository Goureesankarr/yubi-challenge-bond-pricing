"""High-precision reference pricer (exact rationals + 50-digit Decimal).

This is the engine's oracle. Times and amounts come in as exact
``Fraction`` values, and only the transcendental step x^(-e) = exp(-e ln x)
runs in Decimal at 50 significant digits. The float64 production paths
(scalar and vectorized) are tested for parity against it, which turns
"high precision" into a property the test suite checks.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .cashflows import CashflowView

PRECISION = 50


def _dec(f: Fraction) -> Decimal:
    return Decimal(f.numerator) / Decimal(f.denominator)


def reference_dirty(view: CashflowView, y: float | Fraction | Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        yd = y if isinstance(y, Decimal) else (_dec(y) if isinstance(y, Fraction) else Decimal(y))
        m = Decimal(view.compounding)
        ln_x = (Decimal(1) + yd / m).ln()
        total = Decimal(0)
        for a, t in zip(view.amounts, view.times, strict=True):
            e = _dec(t) * m
            total += _dec(a) * (-e * ln_x).exp()
        return +total


def reference_accrued(view: CashflowView) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return _dec(view.accrued)


def reference_clean(view: CashflowView, y: float | Fraction | Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return reference_dirty(view, y) - reference_accrued(view)
