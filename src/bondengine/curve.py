"""Zero curve, bootstrapping, z-spread and key-rate durations.

The curve stores continuously-compounded zero rates at node times (years,
ACT/365F from the curve date) and interpolates *linearly in log discount
factor*, i.e. ``r(t) * t`` is piecewise linear. That choice

* gives piecewise-flat instantaneous forwards, so the curve is local: moving
  one node only changes forwards in its two neighbouring intervals, which
  makes key-rate durations meaningful;
* makes a parallel bump of all node rates an exact parallel shift of the
  whole curve, so the key-rate durations sum to the effective duration
  (a property the test suite checks).

Beyond the last node the last forward is held flat; before the first node
the first zero rate is held flat.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from .cashflows import CashflowView, cashflow_view
from .errors import ConvergenceError, PricingError
from .instruments import Bond


def act365(d1: date, d2: date) -> float:
    return (d2 - d1).days / 365.0


@dataclass(frozen=True)
class ZeroCurve:
    curve_date: date
    times: tuple[float, ...]
    rates: tuple[float, ...]  # continuously compounded

    def __post_init__(self) -> None:
        if len(self.times) != len(self.rates) or not self.times:
            raise PricingError("curve needs equal-length, non-empty times and rates")
        if any(t <= 0 for t in self.times) or any(b <= a for a, b in zip(self.times, self.times[1:], strict=False)):
            raise PricingError("curve node times must be positive and strictly increasing")

    def log_df(self, t: float) -> float:
        if t <= 0:
            return 0.0
        ts, rs = self.times, self.rates
        if t <= ts[0]:
            return -rs[0] * t
        if t >= ts[-1]:
            if len(ts) == 1:
                return -rs[0] * t
            fwd = (rs[-1] * ts[-1] - rs[-2] * ts[-2]) / (ts[-1] - ts[-2])
            return -rs[-1] * ts[-1] - fwd * (t - ts[-1])
        i = bisect.bisect_right(ts, t)
        t0, t1 = ts[i - 1], ts[i]
        w = (t - t0) / (t1 - t0)
        return -((1 - w) * rs[i - 1] * t0 + w * rs[i] * t1)

    def df(self, t: float) -> float:
        return math.exp(self.log_df(t))

    def zero_rate(self, t: float) -> float:
        return -self.log_df(t) / t if t > 0 else self.rates[0]

    def bumped(self, bp: float, node: int | None = None) -> ZeroCurve:
        h = bp * 1e-4
        rates = tuple(r + h if (node is None or i == node) else r for i, r in enumerate(self.rates))
        return ZeroCurve(self.curve_date, self.times, rates)


def _flow_times(view: CashflowView, curve: ZeroCurve) -> list[float]:
    return [act365(curve.curve_date, d) for d in view.dates]


def dirty_from_curve(view: CashflowView, curve: ZeroCurve, z_spread: float = 0.0) -> float:
    """PV per 100 outstanding, discounted on ``curve`` plus a continuous z-spread,
    forward-valued to settlement."""
    t_settle = act365(curve.curve_date, view.settlement)
    pv = math.fsum(
        float(a) * curve.df(t) * math.exp(-z_spread * (t - t_settle))
        for a, t in zip(view.amounts, _flow_times(view, curve), strict=True)
    )
    return pv / curve.df(t_settle)


def _brent(f, lo: float, hi: float, tol: float = 1e-14, max_iter: int = 200) -> float:
    """Brent's method on a bracketed root (bisection-safe)."""
    fa, fb = f(lo), f(hi)
    if fa * fb > 0:
        raise ConvergenceError("root not bracketed")
    a, b = lo, hi
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc, mflag, d = a, fa, True, 0.0
    for _ in range(max_iter):
        if fb == 0 or abs(b - a) < tol:
            return b
        if fa != fc and fb != fc:
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
        else:
            s = b - fb * (b - a) / (fb - fa)
        cond = (
            not ((3 * a + b) / 4 < s < b or b < s < (3 * a + b) / 4)
            or (mflag and abs(s - b) >= abs(b - c) / 2)
            or (not mflag and abs(s - b) >= abs(c - d) / 2)
        )
        if cond:
            s = (a + b) / 2
            mflag = True
        else:
            mflag = False
        fs = f(s)
        d, c, fc = c, b, fb
        if fa * fs < 0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b, fa, fb = b, a, fb, fa
    raise ConvergenceError("Brent did not converge")


def z_spread(view: CashflowView, curve: ZeroCurve, dirty: float) -> float:
    return _brent(lambda z: dirty_from_curve(view, curve, z) - dirty, -0.5, 2.0)


def bootstrap(curve_date: date, instruments: Sequence[tuple[Bond, float]], settlement: date | None = None) -> ZeroCurve:
    """Sequentially solve one node per instrument so each reprices exactly.

    ``instruments`` are ``(bond, clean_price)`` pairs; nodes sit at each
    bond's final cash-flow time. Instruments must have distinct maturities.
    """
    settle = settlement or curve_date
    views = sorted(
        ((cashflow_view(b, settle), px) for b, px in instruments),
        key=lambda vp: vp[0].dates[-1],
    )
    times: list[float] = []
    rates: list[float] = []
    for view, clean in views:
        t_node = act365(curve_date, view.dates[-1])
        if times and t_node <= times[-1]:
            raise PricingError("bootstrap instruments must have distinct maturities")
        target = clean + float(view.accrued)

        def resid(r: float, view: CashflowView = view, t_node: float = t_node, target: float = target) -> float:
            c = ZeroCurve(curve_date, (*times, t_node), (*rates, r))
            return dirty_from_curve(view, c) - target

        rates.append(_brent(resid, -0.2, 1.0))
        times.append(t_node)
    return ZeroCurve(curve_date, tuple(times), tuple(rates))


def key_rate_durations(view: CashflowView, curve: ZeroCurve, bp: float = 1.0) -> list[float]:
    """Central-difference sensitivity to each node (duration units)."""
    p0 = dirty_from_curve(view, curve)
    h = bp * 1e-4
    out = []
    for i in range(len(curve.times)):
        up = dirty_from_curve(view, curve.bumped(bp, i))
        dn = dirty_from_curve(view, curve.bumped(-bp, i))
        out.append(-(up - dn) / (2 * h * p0))
    return out


def effective_duration(view: CashflowView, curve: ZeroCurve, bp: float = 1.0) -> float:
    p0 = dirty_from_curve(view, curve)
    h = bp * 1e-4
    up = dirty_from_curve(view, curve.bumped(bp))
    dn = dirty_from_curve(view, curve.bumped(-bp))
    return -(up - dn) / (2 * h * p0)
