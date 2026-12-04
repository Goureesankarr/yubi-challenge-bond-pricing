"""Price elasticity of demand for bonds.

Two complementary estimators:

1. **Book-building / auction demand curve.** Investors bid (yield, quantity).
   At a cut-off yield y*, demand Q(y*) is the total size bid at yields <= y*.
   The issuer clears the issue size S at the lowest y* with Q(y*) >= S. Bond
   maths converts yield sensitivity of demand into *price* elasticity:

       eps_P = (dQ/Q) / (dP/P) = (d ln Q / dy) / (d ln P / dy)
             = -(d ln Q / dy) / D_mod

   so the elasticity is linked to the instrument's modified duration, which
   comes from the pricing engine.

2. **Log-log regression on observed (price, volume) pairs.**
   ``ln Q = alpha + eps * ln P + noise``, with OLS, a heteroskedasticity-robust
   (HC1) standard error and a seeded bootstrap confidence interval, so the
   estimate always comes with its uncertainty.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from .cashflows import CashflowView
from .errors import PricingError
from .pricing import dirty_price, risk


@dataclass(frozen=True)
class Bid:
    investor: str
    yield_: float
    quantity: float


@dataclass(frozen=True)
class AuctionResult:
    issue_size: float
    total_demand: float
    bid_to_cover: float
    clearing_yield: float
    clearing_price: float  # clean, per 100
    allotted: float
    pro_rata_at_margin: float  # fill ratio for bids exactly at the cut-off
    yield_semi_elasticity: float  # d ln Q / dy, per unit yield (local, arc)
    price_elasticity: float  # (dQ/Q)/(dP/P) at the clearing point

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def clear_auction(bids: Sequence[Bid], issue_size: float, view: CashflowView, arc_bp: float = 10.0) -> AuctionResult:
    """Uniform-price auction: everybody pays the cut-off yield's price."""
    if issue_size <= 0:
        raise PricingError("issue size must be positive")
    good = sorted((b for b in bids if b.quantity > 0 and math.isfinite(b.yield_)), key=lambda b: b.yield_)
    total = math.fsum(b.quantity for b in good)
    if total < issue_size:
        raise PricingError(f"under-subscribed: demand {total} < issue size {issue_size}")
    ys = np.array([b.yield_ for b in good])
    qs = np.cumsum([b.quantity for b in good])
    k = int(np.searchsorted(qs, issue_size, side="left"))
    y_star = float(ys[k])
    below = math.fsum(b.quantity for b in good if b.yield_ < y_star)
    at = math.fsum(b.quantity for b in good if b.yield_ == y_star)
    pro_rata = (issue_size - below) / at

    def demand(y: float) -> float:
        return float(qs[np.searchsorted(ys, y, side="right") - 1]) if y >= ys[0] else 0.0

    h = arc_bp * 1e-4
    q_mid, q_up, q_dn = demand(y_star), demand(y_star + h), demand(y_star - h)
    if q_dn > 0:  # central arc
        semi = (math.log(q_up) - math.log(q_dn)) / (2 * h)
    else:  # one-sided arc when the cut-off sits at the bottom of the book
        semi = (math.log(q_up) - math.log(q_mid)) / h
    d_mod = risk(view, y_star).modified_duration
    clean = dirty_price(view, y_star) - float(view.accrued)
    return AuctionResult(
        issue_size=issue_size,
        total_demand=total,
        bid_to_cover=total / issue_size,
        clearing_yield=y_star,
        clearing_price=clean,
        allotted=issue_size,
        pro_rata_at_margin=pro_rata,
        yield_semi_elasticity=semi,
        price_elasticity=-semi / d_mod,
    )


@dataclass(frozen=True)
class ElasticityEstimate:
    elasticity: float
    intercept: float
    std_error_hc1: float
    ci_low: float
    ci_high: float
    r_squared: float
    n: int

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def estimate_loglog(
    prices: Sequence[float] | np.ndarray,
    quantities: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 7,
    alpha: float = 0.05,
) -> ElasticityEstimate:
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(q) & (p > 0) & (q > 0)
    x, y = np.log(p[mask]), np.log(q[mask])
    n = x.size
    if n < 3 or np.ptp(x) == 0:
        raise PricingError("need >= 3 observations with price variation")
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = (X * resid[:, None] ** 2).T @ X
    cov = xtx_inv @ meat @ xtx_inv * n / (n - 2)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb, yb = x[idx], y[idx]
    xm, ym = xb.mean(axis=1, keepdims=True), yb.mean(axis=1, keepdims=True)
    sxx = ((xb - xm) ** 2).sum(axis=1)
    slopes = np.where(sxx > 0, ((xb - xm) * (yb - ym)).sum(axis=1) / np.where(sxx > 0, sxx, 1), np.nan)
    lo, hi = np.nanquantile(slopes, [alpha / 2, 1 - alpha / 2])
    return ElasticityEstimate(
        elasticity=float(beta[1]),
        intercept=float(beta[0]),
        std_error_hc1=float(math.sqrt(cov[1, 1])),
        ci_low=float(lo),
        ci_high=float(hi),
        r_squared=r2,
        n=int(n),
    )
