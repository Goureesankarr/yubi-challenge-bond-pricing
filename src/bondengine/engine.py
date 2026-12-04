"""Streaming pricing engine: market-data ticks in, consistent price/risk out.

Pipeline per micro-batch:

    ticks -> static validation -> conflation (latest seq per bond wins)
          -> vectorized yield solve (PRICE quotes) / direct (YIELD quotes)
          -> fat-finger jump guard (yield space) -> commit -> vectorized risk

Micro-batching is the main latency/throughput knob. A batch of 1 gives the
lowest per-tick latency. Larger batches spread NumPy's fixed per-call cost
over many ticks (much higher throughput) at the price of queueing delay.
Conflation means a burst of 50 updates to one bond costs one solve, not 50.

The engine is single-writer by design: all state mutation happens in
``on_batch`` on one thread. Ordering is decided by the feed's ``seq``, never
by wall-clock time, so a replay of the same feed produces bit-identical state
(determinism invariant).
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .errors import BondEngineError
from .instruments import Bond
from .marketdata import QuoteKind, Reject, Tick, TickValidator, ValidationConfig
from .pricing import risk_from_arrays, solve_yield_arrays
from .vectorized import CompiledBook, compile_book, risk_batch, yield_batch

RISK_FIELDS = (
    "clean_price",
    "dirty_price",
    "accrued",
    "yield",
    "macaulay_duration",
    "modified_duration",
    "convexity",
    "dv01",
    "yield_elasticity",
)


@dataclass
class BatchStats:
    n_in: int = 0
    n_applied: int = 0
    n_conflated: int = 0
    latency_ns: int = 0


@dataclass
class EngineStats:
    batches: list[BatchStats] = field(default_factory=list)

    def latency_percentiles_us(self) -> dict[str, float]:
        lat = np.array([b.latency_ns for b in self.batches], dtype=np.float64) / 1e3
        if lat.size == 0:
            return {}
        p50, p95, p99, pmax = np.percentile(lat, [50, 95, 99, 100])
        return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "max": float(pmax)}


class PricingEngine:
    def __init__(
        self,
        bonds: Sequence[Bond],
        trade_date: date,
        config: ValidationConfig | None = None,
        book: CompiledBook | None = None,
        scalar_threshold: int = 8,
    ) -> None:
        self.scalar_threshold = scalar_threshold
        self.bonds = list(bonds)
        self.trade_date = trade_date
        self.book = book if book is not None else compile_book(self.bonds, trade_date)
        self.validator = TickValidator(self.book.ids, config)
        n = len(self.book)
        self.state = {f: np.full(n, np.nan) for f in RISK_FIELDS}
        self.last_seq = np.full(n, -1, dtype=np.int64)
        self.stats = EngineStats()
        self.conflated = 0
        # jump confirmation: (reference yield, streak) of consecutive outliers per row
        self._jump_ref: dict[int, tuple[float, int]] = {}

    # ------------------------------------------------------------------ core
    def on_batch(self, ticks: Iterable[Tick | tuple[Reject, str]]) -> BatchStats:
        t0 = time.perf_counter_ns()
        v = self.validator
        idx = self.book.index
        pending: dict[int, Tick] = {}
        bs = BatchStats()
        for t in ticks:
            bs.n_in += 1
            if not isinstance(t, Tick):
                v.reject(t[0])
                continue
            reason = v.check(t)
            row = idx.get(t.bond_id, -1)
            if reason is None and row in pending and t.seq <= pending[row].seq:
                reason = Reject.STALE_SEQ
            if reason is not None:
                v.reject(reason)
                continue
            if row in pending:
                bs.n_conflated += 1
            pending[row] = t

        if pending:
            rows = np.fromiter(pending.keys(), dtype=np.int64, count=len(pending))
            ticks_ = list(pending.values())
            mids = np.array([t.mid for t in ticks_])
            is_px = np.array([t.kind is QuoteKind.PRICE for t in ticks_])
            y, ok = self._solve(rows, mids, is_px)
            ok &= y > -self.book.M[rows]
            prev = self.state["yield"][rows]
            jump = np.isfinite(prev) & (np.abs(y - prev) * 1e4 > v.cfg.max_jump_bp)
            jump &= ok
            for i in np.flatnonzero(jump):
                if self._confirm_jump(int(rows[i]), float(y[i])):
                    jump[i] = False
            for i in np.flatnonzero(~ok):
                v.reject(Reject.OUT_OF_BAND)
                v.consume(ticks_[i])
            for i in np.flatnonzero(ok & jump):
                v.reject(Reject.JUMP)
                v.consume(ticks_[i])
            good = ok & ~jump
            if good.any():
                gr, gy = rows[good], y[good]
                rk = self._risk(gr, gy)
                for f in RISK_FIELDS:
                    self.state[f][gr] = rk[f]
                for i in np.flatnonzero(good):
                    v.commit(ticks_[i], float(y[i]))
                    self.last_seq[rows[i]] = ticks_[i].seq
                    self._jump_ref.pop(int(rows[i]), None)
                bs.n_applied = int(good.sum())
        self.conflated += bs.n_conflated
        bs.latency_ns = time.perf_counter_ns() - t0
        self.stats.batches.append(bs)
        return bs

    # ------------------------------------------------- adaptive scalar/vector
    def _flows(self, row: int) -> tuple[list[float], list[float], int]:
        a, b = self.book.offsets[row], self.book.offsets[row + 1]
        return self.book.amounts[a:b].tolist(), self.book.exps[a:b].tolist(), int(self.book.M[row])

    def _solve(self, rows: np.ndarray, mids: np.ndarray, is_px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mid yield per row. Small batches take the scalar path (no NumPy
        call overhead, about 15 us per solve); large batches take the vectorized
        path. Both use the same algorithm and agree to ~1e-15 (tested)."""
        y = mids.copy()
        ok = np.ones(rows.size, dtype=bool)
        if not is_px.any():
            return y, ok
        if rows.size <= self.scalar_threshold:
            for i in np.flatnonzero(is_px):
                r = int(rows[i])
                a, e, m = self._flows(r)
                g = float(self.state["yield"][r])
                try:
                    y[i] = solve_yield_arrays(
                        a, e, m, float(mids[i] + self.book.accrued[r]), g if np.isfinite(g) else None
                    )[0]
                except BondEngineError:
                    y[i], ok[i] = np.nan, False
            return y, ok
        pr = rows[is_px]
        ys, _, conv = yield_batch(self.book, pr, mids[is_px] + self.book.accrued[pr], guess=self.state["yield"][pr])
        y[is_px] = ys
        ok[is_px] = conv
        return y, ok

    def _risk(self, rows: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
        if rows.size > self.scalar_threshold:
            return risk_batch(self.book, rows, y)
        out = {f: np.empty(rows.size) for f in RISK_FIELDS}
        for i, r in enumerate(rows.tolist()):
            a, e, m = self._flows(r)
            rm = risk_from_arrays(a, e, m, float(y[i]), float(self.book.accrued[r])).as_dict()
            for f in RISK_FIELDS:
                out[f][i] = rm[f]
        return out

    def _confirm_jump(self, row: int, y: float) -> bool:
        """A large move is accepted once ``confirm_ticks`` consecutive outliers
        agree with each other (within the jump band). This stops one bad first
        print from becoming a permanent anchor, and lets genuine regime shifts
        through after confirmation."""
        cfg = self.validator.cfg
        ref = self._jump_ref.get(row)
        if ref is not None and abs(y - ref[0]) * 1e4 <= cfg.max_jump_bp:
            streak = ref[1] + 1
        else:
            streak = 1
        if streak >= cfg.confirm_ticks:
            self._jump_ref.pop(row, None)
            return True
        self._jump_ref[row] = (y, streak)
        return False

    def run(self, stream: Iterable[Tick | tuple[Reject, str]], batch_size: int = 512) -> None:
        for batch in _chunks(stream, batch_size):
            self.on_batch(batch)

    # -------------------------------------------------------------- snapshot
    def snapshot(self) -> list[dict[str, object]]:
        out = []
        for i, b in enumerate(self.bonds):
            row: dict[str, object] = {
                "bond_id": b.bond_id,
                "settlement": self.book.settlement[i].isoformat(),
                "last_seq": int(self.last_seq[i]),
            }
            for f in RISK_FIELDS:
                val = float(self.state[f][i])
                row[f] = None if np.isnan(val) else val
            out.append(row)
        return out


def _chunks(it: Iterable[Tick | tuple[Reject, str]], n: int) -> Iterator[list[Tick | tuple[Reject, str]]]:
    buf: list[Tick | tuple[Reject, str]] = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf
