"""Vectorized batch pricing (NumPy, flat CSR cash-flow layout).

A book of N bonds is *compiled* once per settlement date into flat arrays
holding every live cash flow back to back (compressed-sparse-row layout):

    amounts[F], exps[F]   amount and discount exponent e = m*t of each flow
    offsets[N+1]          bond i owns flows offsets[i] : offsets[i+1]

Pricing a batch is then a few fused array passes with no Python loop per
bond or per cash flow:

    lx  = log1p(y / m)                      (one per bond)
    pv  = amounts * exp(-exps * lx[owner])  (one per cash flow)
    P   = add.reduceat(pv, segment_starts)  (segment sum per bond)

Why CSR and not a dense (N, K) matrix: cash-flow counts are very ragged. A
40-year quarterly bond has 160 flows and a 2-year annual bond has 2, so
padding to K = max wastes most of the work and memory. With CSR the cost is
proportional to the total number of live flows F. ``reduceat`` sums each
segment sequentially in a fixed order, so results are bit-for-bit
reproducible.

The yield solver is the same safeguarded Newton as the scalar path, run in
lock-step across bonds with per-bond brackets. Converged bonds are dropped
from the working set every iteration, so the cost tracks the remaining
unconverged bonds and not N x max_iter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .cashflows import cashflow_view, settlement_date
from .errors import PricingError
from .instruments import Bond

MAX_ITER = 100
PRICE_TOL = 1e-13
YIELD_TOL = 1e-14


@dataclass
class CompiledBook:
    ids: list[str]
    index: dict[str, int]
    settlement: list[date]
    amounts: np.ndarray  # (F,) per 100 outstanding
    exps: np.ndarray  # (F,) m * t
    offsets: np.ndarray  # (N+1,)
    n_flows: np.ndarray  # (N,)
    M: np.ndarray  # (N,) compounding frequency
    accrued: np.ndarray  # (N,)
    floor: np.ndarray  # (N,) value of flows with zero exponent
    _all: np.ndarray = field(init=False, repr=False)
    _full: _Segs | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self._all = np.arange(len(self.ids))

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def total_flows(self) -> int:
        return int(self.offsets[-1])


def compile_book(bonds: Sequence[Bond], trade_date: date) -> CompiledBook:
    ids = [b.bond_id for b in bonds]
    if len(set(ids)) != len(ids):
        raise PricingError("duplicate bond_id in book")
    views = [cashflow_view(b, settlement_date(b, trade_date)) for b in bonds]
    amounts: list[float] = []
    exps: list[float] = []
    n_flows = np.empty(len(views), dtype=np.int64)
    for i, v in enumerate(views):
        a, e = v.float_arrays()
        amounts.extend(a)
        exps.extend(e)
        n_flows[i] = len(a)
    offsets = np.zeros(len(views) + 1, dtype=np.int64)
    np.cumsum(n_flows, out=offsets[1:])
    A = np.asarray(amounts, dtype=np.float64)
    E = np.asarray(exps, dtype=np.float64)
    zero_e = np.where(E == 0, A, 0.0)
    floor = np.add.reduceat(zero_e, offsets[:-1]) if len(views) else np.zeros(0)
    return CompiledBook(
        ids=ids,
        index={bid: i for i, bid in enumerate(ids)},
        settlement=[v.settlement for v in views],
        amounts=A,
        exps=E,
        offsets=offsets,
        n_flows=n_flows,
        M=np.array([v.compounding for v in views], dtype=np.float64),
        accrued=np.array([float(v.accrued) for v in views]),
        floor=floor,
    )


@dataclass
class _Segs:
    """A gathered working set of bonds: their flows packed contiguously."""

    A: np.ndarray
    E: np.ndarray
    owner: np.ndarray  # local bond index of each flow
    starts: np.ndarray  # local segment starts
    lens: np.ndarray

    def subset(self, sel: np.ndarray) -> _Segs:
        lens = self.lens[sel]
        starts = np.zeros(sel.size, dtype=np.int64)
        if sel.size:
            np.cumsum(lens[:-1], out=starts[1:])
        idx = np.arange(int(lens.sum())) - np.repeat(starts, lens) + np.repeat(self.starts[sel], lens)
        return _Segs(self.A[idx], self.E[idx], np.repeat(np.arange(sel.size), lens), starts, lens)


def _gather(book: CompiledBook, rows: np.ndarray) -> _Segs:
    """Working set for ``rows``. Cost is O(flows of the selected bonds), never
    O(whole book): the full-book view is built once and cached."""
    if rows.size == len(book) and np.array_equal(rows, book._all):
        if book._full is None:
            book._full = _Segs(
                book.amounts, book.exps, np.repeat(book._all, book.n_flows), book.offsets[:-1], book.n_flows
            )
        return book._full
    lens = book.n_flows[rows]
    starts = np.zeros(rows.size, dtype=np.int64)
    if rows.size:
        np.cumsum(lens[:-1], out=starts[1:])
    idx = np.arange(int(lens.sum())) - np.repeat(starts, lens) + np.repeat(book.offsets[rows], lens)
    return _Segs(book.amounts[idx], book.exps[idx], np.repeat(np.arange(rows.size), lens), starts, lens)


def _pv(s: _Segs, y: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-flow PV and per-flow time t = e/m."""
    lx = np.log1p(y / m)
    pv = s.A * np.exp(-s.E * lx[s.owner])
    return pv, s.E / m[s.owner]


def _seg_sum(s: _Segs, v: np.ndarray) -> np.ndarray:
    return np.add.reduceat(v, s.starts) if s.starts.size else np.zeros(0)


def dirty_batch(book: CompiledBook, rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows)
    y = np.asarray(y, dtype=np.float64)
    m = book.M[rows]
    if np.any(~np.isfinite(y)) or np.any(y <= -m):
        raise PricingError("yield outside domain in batch")
    s = _gather(book, rows)
    pv, _ = _pv(s, y, m)
    return _seg_sum(s, pv)


def risk_batch(book: CompiledBook, rows: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    rows = np.asarray(rows)
    y = np.asarray(y, dtype=np.float64)
    m = book.M[rows]
    s = _gather(book, rows)
    pv, t = _pv(s, y, m)
    p = _seg_sum(s, pv)
    x = 1.0 + y / m
    mac = _seg_sum(s, t * pv) / p
    mod = mac / x
    cvx = _seg_sum(s, pv * t * (t + 1.0 / m[s.owner])) / (p * x * x)
    acc = book.accrued[rows]
    return {
        "dirty_price": p,
        "clean_price": p - acc,
        "accrued": acc,
        "yield": y,
        "macaulay_duration": mac,
        "modified_duration": mod,
        "convexity": cvx,
        "dv01": mod * p * 1e-4,
        "yield_elasticity": -mod * y,
    }


def yield_batch(
    book: CompiledBook,
    rows: np.ndarray,
    target_dirty: np.ndarray,
    guess: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve P_i(y_i) = target_i for every row.

    Returns ``(yields, iterations, converged)``. Rows whose target cannot be
    reached (non-positive, or below the undiscountable flows) come back NaN
    with ``converged=False``. They are never silently clamped.
    """
    rows = np.asarray(rows)
    tgt = np.asarray(target_dirty, dtype=np.float64)
    n = rows.size
    m = book.M[rows]
    valid = np.isfinite(tgt) & (tgt > book.floor[rows]) & (tgt > 0)

    lo = -m * (1 - 1e-12)
    hi = np.ones(n)
    y = np.where(valid, 0.05, np.nan)
    if guess is not None:
        g = np.asarray(guess, dtype=np.float64)
        ok = np.isfinite(g) & (g > lo) & (g < 1.0)
        y = np.where(valid & ok, g, y)

    iters = np.zeros(n, dtype=np.int64)
    converged = np.zeros(n, dtype=bool)
    act = np.flatnonzero(valid)
    s = _gather(book, rows).subset(act) if act.size < n else _gather(book, rows)

    # make sure the upper bracket really brackets: P(hi) <= target (vectorized doubling)
    for _ in range(25):
        pv, _ = _pv(s, hi[act], m[act])
        need = _seg_sum(s, pv) > tgt[act]
        if not need.any():
            break
        hi[act[need]] *= 2

    for it in range(1, MAX_ITER + 1):
        if act.size == 0:
            break
        ya, ma, ta = y[act], m[act], tgt[act]
        pv, t = _pv(s, ya, ma)
        p = _seg_sum(s, pv)
        dp = -_seg_sum(s, pv * t) / (1.0 + ya / ma)
        f = p - ta
        hit = np.abs(f) <= PRICE_TOL * np.maximum(1.0, ta)
        lo[act] = np.where(f > 0, ya, lo[act])
        hi[act] = np.where(f < 0, ya, hi[act])
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = ya - f / dp
        bad = ~((y_new > lo[act]) & (y_new < hi[act]))
        y_new = np.where(bad, 0.5 * (lo[act] + hi[act]), y_new)
        small = np.abs(y_new - ya) <= YIELD_TOL * np.maximum(1.0, np.abs(ya))
        # on a price hit still take the (tiny, in-bracket) Newton step: it removes the
        # residual yield error that a price tolerance leaves on very short bonds
        y[act] = np.where(hit & bad, ya, y_new)
        iters[act] = it
        fin = hit | small
        converged[act[fin]] = True
        keep = ~fin
        if not keep.all():
            act = act[keep]
            s = s.subset(np.flatnonzero(keep))
    return y, iters, converged
