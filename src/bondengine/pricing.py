"""Scalar price <-> yield analytics and yield-based risk.

The price function for compounding frequency m is

    P(y) = sum_k a_k * x^(-e_k),    x = 1 + y/m,   e_k = m * t_k

For positive cash flows P is strictly decreasing and convex in y on the
domain y > -m, so the root of P(y) = target exists and is unique whenever
target lies in (sum of the e_k = 0 flows, +inf). The solver is a
*safeguarded Newton*: Newton steps (quadratic convergence) inside a bracket
that shrinks every iteration, with bisection whenever a Newton step would
leave the bracket. That gives Newton's speed with bisection's guaranteed
convergence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .cashflows import CashflowView
from .errors import ConvergenceError, PricingError

YIELD_TOL = 1e-14
PRICE_TOL = 1e-13
MAX_ITER = 200


def _validate_yield(y: float, m: int) -> None:
    if not math.isfinite(y) or y <= -m:
        raise PricingError(f"yield {y!r} outside domain (> {-m})")


def dirty_from_yield_arrays(amounts: Sequence[float], exps: Sequence[float], m: int, y: float) -> float:
    _validate_yield(y, m)
    lx = math.log1p(y / m)
    return math.fsum(a * math.exp(-e * lx) for a, e in zip(amounts, exps, strict=True))


def _price_and_slope(amounts: Sequence[float], exps: Sequence[float], m: int, y: float) -> tuple[float, float]:
    lx = math.log1p(y / m)
    p_terms, d_terms = [], []
    for a, e in zip(amounts, exps, strict=True):
        df = math.exp(-e * lx)
        p_terms.append(a * df)
        d_terms.append(-a * (e / m) * df)
    x = 1.0 + y / m
    return math.fsum(p_terms), math.fsum(d_terms) / x


def solve_yield_arrays(
    amounts: Sequence[float],
    exps: Sequence[float],
    m: int,
    target_dirty: float,
    guess: float | None = None,
) -> tuple[float, int]:
    """Return ``(yield, iterations)`` such that P(yield) == target_dirty."""
    if not math.isfinite(target_dirty) or target_dirty <= 0:
        raise PricingError(f"target dirty price must be positive and finite, got {target_dirty!r}")
    floor = math.fsum(a for a, e in zip(amounts, exps, strict=True) if e == 0)
    if target_dirty <= floor:
        raise PricingError("target price below the value of undiscountable cash flows")

    lo, hi = -m * (1 - 1e-12), max(1.0, 2 * (guess or 0.0) + 0.5)
    while dirty_from_yield_arrays(amounts, exps, m, hi) > target_dirty:
        hi *= 2
        if hi > 1e6:
            raise ConvergenceError("cannot bracket yield (price too low)")
    y = guess if guess is not None and lo < guess < hi else min(max(0.05, lo / 2), hi / 2)

    for it in range(1, MAX_ITER + 1):
        p, dp = _price_and_slope(amounts, exps, m, y)
        f = p - target_dirty
        if abs(f) <= PRICE_TOL * max(1.0, target_dirty):
            step = y - f / dp if dp != 0 else y
            return (step if lo <= step <= hi else y), it
        if f > 0:
            lo = y
        else:
            hi = y
        y_new = y - f / dp if dp != 0 else (lo + hi) / 2
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) <= YIELD_TOL * max(1.0, abs(y)):
            return y_new, it
        y = y_new
    raise ConvergenceError(f"yield solver did not converge in {MAX_ITER} iterations")


@dataclass(frozen=True)
class RiskMeasures:
    dirty_price: float
    clean_price: float
    accrued: float
    yield_: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float  # price change per 100 face for a 1bp fall in yield
    yield_elasticity: float  # (dP/P)/(dy/y) = -D_mod * y

    def as_dict(self) -> dict[str, float]:
        d = asdict(self)
        d["yield"] = d.pop("yield_")
        return d


def risk_from_arrays(amounts: Sequence[float], exps: Sequence[float], m: int, y: float, accrued: float) -> RiskMeasures:
    _validate_yield(y, m)
    lx = math.log1p(y / m)
    x = 1.0 + y / m
    pv, t_pv, conv = [], [], []
    for a, e in zip(amounts, exps, strict=True):
        df = math.exp(-e * lx)
        t = e / m
        pv.append(a * df)
        t_pv.append(t * a * df)
        conv.append(a * t * (t + 1.0 / m) * df)
    p = math.fsum(pv)
    mac = math.fsum(t_pv) / p
    mod = mac / x
    cvx = math.fsum(conv) / (p * x * x)
    return RiskMeasures(
        dirty_price=p,
        clean_price=p - accrued,
        accrued=accrued,
        yield_=y,
        macaulay_duration=mac,
        modified_duration=mod,
        convexity=cvx,
        dv01=mod * p * 1e-4,
        yield_elasticity=-mod * y,
    )


# ---- CashflowView conveniences -------------------------------------------------


def dirty_price(view: CashflowView, y: float) -> float:
    a, e = view.float_arrays()
    return dirty_from_yield_arrays(a, e, view.compounding, y)


def clean_price(view: CashflowView, y: float) -> float:
    return dirty_price(view, y) - float(view.accrued)


def yield_from_clean(view: CashflowView, clean: float, guess: float | None = None) -> float:
    a, e = view.float_arrays()
    return solve_yield_arrays(a, e, view.compounding, clean + float(view.accrued), guess)[0]


def yield_from_dirty(view: CashflowView, dirty: float, guess: float | None = None) -> float:
    a, e = view.float_arrays()
    return solve_yield_arrays(a, e, view.compounding, dirty, guess)[0]


def risk(view: CashflowView, y: float) -> RiskMeasures:
    a, e = view.float_arrays()
    return risk_from_arrays(a, e, view.compounding, y, float(view.accrued))
