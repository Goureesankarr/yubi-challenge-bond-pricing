"""Runtime invariant audit.

The test suite proves the invariants on generated data. This module checks
them again *on the evaluation data at run time* and writes the results into
the report, so every run carries evidence that its own numbers are right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cashflows import cashflow_view
from .engine import PricingEngine
from .reference import reference_dirty
from .vectorized import dirty_batch, yield_batch

PARITY_TOL = 1e-9  # per 100 face, float64 engine vs 50-digit reference
ROUNDTRIP_TOL = 1e-10  # yield units
DV01_REL_TOL = 1e-5  # O(h^2) truncation of a 1bp central difference


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    worst: float

    def as_dict(self) -> dict[str, object]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail, "worst": self.worst}


def run_audit(engine: PricingEngine, parity_sample: int = 200) -> list[Check]:
    book = engine.book
    y_all = engine.state["yield"]
    rows = np.flatnonzero(np.isfinite(y_all))
    checks: list[Check] = []
    if rows.size == 0:
        return [Check("priced_bonds", False, "no bond received a valid quote", 0.0)]
    y = y_all[rows]

    # 1. dirty = clean + accrued (accounting identity)
    ident = np.abs(engine.state["dirty_price"][rows] - engine.state["clean_price"][rows] - book.accrued[rows])
    checks.append(
        Check("dirty_eq_clean_plus_accrued", bool(ident.max() <= 1e-12), f"{rows.size} bonds", float(ident.max()))
    )

    # 2. price -> yield -> price round trip
    p = dirty_batch(book, rows, y)
    y2, _, conv = yield_batch(book, rows, p)
    rt = np.abs(y2 - y)
    checks.append(
        Check(
            "yield_roundtrip",
            bool(conv.all() and np.nanmax(rt) <= ROUNDTRIP_TOL),
            f"{int(conv.sum())}/{rows.size} converged",
            float(np.nanmax(rt)),
        )
    )

    # 3. strict monotonicity: P(y - 1bp) > P(y) > P(y + 1bp)
    up = dirty_batch(book, rows, y + 1e-4)
    dn = dirty_batch(book, rows, y - 1e-4)
    mono = bool(np.all(dn > p) and np.all(p > up))
    checks.append(Check("price_strictly_decreasing_in_yield", mono, "+/-1bp bump", 0.0))

    # 4. convexity: P(y-h) + P(y+h) - 2P(y) > 0
    cvx_ok = bool(np.all(up + dn - 2 * p > 0))
    checks.append(Check("positive_convexity", cvx_ok, "second difference > 0", 0.0))

    # 5. analytic DV01 vs central finite difference
    fd = (dn - up) / 2
    rel = np.abs(engine.state["dv01"][rows] - fd) / np.maximum(fd, 1e-300)
    checks.append(
        Check(
            "dv01_analytic_vs_fd",
            bool(rel.max() <= DV01_REL_TOL),
            "relative error, 1bp central difference",
            float(rel.max()),
        )
    )

    # 6. float64 engine vs 50-digit exact reference
    rng = np.random.default_rng(0)
    pick = rows if rows.size <= parity_sample else rng.choice(rows, parity_sample, replace=False)
    worst = 0.0
    for r in pick:
        b = engine.bonds[int(r)]
        v = cashflow_view(b, book.settlement[int(r)])
        ref = float(reference_dirty(v, float(y_all[r])))
        worst = max(worst, abs(ref - float(engine.state["dirty_price"][r])))
    checks.append(
        Check("parity_vs_exact_reference", worst <= PARITY_TOL, f"{len(pick)} bonds, tol {PARITY_TOL:g} per 100", worst)
    )

    # 7. finite outputs for every priced bond
    finite = all(np.all(np.isfinite(engine.state[f][rows])) for f in engine.state)
    checks.append(Check("finite_outputs", finite, f"{rows.size} priced bonds", 0.0))
    return checks
