import hashlib
import math
from datetime import date

import numpy as np
import pytest

from bondengine import pricing
from bondengine.cashflows import cashflow_view, settlement_date
from bondengine.datagen import generate_ticks, random_universe
from bondengine.engine import RISK_FIELDS, PricingEngine
from bondengine.marketdata import QuoteKind, Reject, Tick, ValidationConfig
from bondengine.vectorized import compile_book, dirty_batch, risk_batch, yield_batch

TD = date(2026, 12, 4)


@pytest.fixture(scope="module")
def universe():
    return random_universe(600, TD, seed=99)  # out-of-sample seed (sample data uses 2026)


@pytest.fixture(scope="module")
def book(universe):
    return compile_book(universe, TD)


def _ticks(rows):
    out = []
    for r in rows:
        try:
            out.append(
                Tick(
                    int(r["seq"]),
                    r["bond_id"],
                    QuoteKind(r["kind"]),
                    float(r["bid"] or "nan"),
                    float(r["ask"] or "nan"),
                )
            )
        except ValueError:
            continue
    return out


# ---------------------------------------------------------------- vectorized
def test_vectorized_equals_scalar(universe, book):
    rng = np.random.default_rng(1)
    y = rng.uniform(-0.01, 0.2, len(book))
    rows = np.arange(len(book))
    p = dirty_batch(book, rows, y)
    rk = risk_batch(book, rows, y)
    for i, b in enumerate(universe):
        v = cashflow_view(b, settlement_date(b, TD))
        r = pricing.risk(v, float(y[i]))
        assert p[i] == pytest.approx(r.dirty_price, abs=1e-11)
        assert rk["modified_duration"][i] == pytest.approx(r.modified_duration, rel=1e-12)
        assert rk["convexity"][i] == pytest.approx(r.convexity, rel=1e-11)


def test_yield_batch_round_trip_and_fault_isolation(book):
    rows = np.arange(len(book))
    y = np.random.default_rng(2).uniform(-0.01, 0.3, len(book))
    tgt = dirty_batch(book, rows, y)
    tgt[::50] = np.nan  # poison some rows
    tgt[1::97] = -5.0
    ys, iters, conv = yield_batch(book, rows, tgt)
    bad = ~np.isfinite(tgt) | (tgt <= 0)
    assert not conv[bad].any() and np.isnan(ys[bad]).all()
    assert conv[~bad].all()
    assert np.max(np.abs(ys[~bad] - y[~bad])) < 1e-12
    assert iters.max() <= 20


def test_subset_and_permutation_invariance(book):
    rng = np.random.default_rng(3)
    y = rng.uniform(0.0, 0.1, len(book))
    full = dirty_batch(book, np.arange(len(book)), y)
    perm = rng.permutation(len(book))[:200]
    assert np.array_equal(dirty_batch(book, perm, y[perm]), full[perm])


def test_compile_is_deterministic(universe):
    a, b = compile_book(universe, TD), compile_book(universe, TD)
    assert a.amounts.tobytes() == b.amounts.tobytes() and a.exps.tobytes() == b.exps.tobytes()


# ---------------------------------------------------------------- engine
def _snapshot_hash(eng: PricingEngine) -> str:
    h = hashlib.sha256()
    for f in RISK_FIELDS:
        h.update(eng.state[f].tobytes())
    return h.hexdigest()


def test_replay_is_deterministic(universe, book):
    ticks = _ticks(generate_ticks(universe, TD, 5000, seed=5))
    e1 = PricingEngine(universe, TD, book=book)
    e2 = PricingEngine(universe, TD, book=book)
    e1.run(iter(ticks), 256)
    e2.run(iter(ticks), 256)
    assert _snapshot_hash(e1) == _snapshot_hash(e2)


def test_replaying_feed_is_idempotent(universe, book):
    ticks = _ticks(generate_ticks(universe, TD, 3000, seed=6))
    eng = PricingEngine(universe, TD, book=book)
    eng.run(iter(ticks), 128)
    h = _snapshot_hash(eng)
    accepted = eng.validator.stats.accepted
    eng.run(iter(ticks), 128)  # identical replay: every tick is stale now
    assert _snapshot_hash(eng) == h
    assert eng.validator.stats.accepted == accepted


def test_batch_size_and_path_invariance_on_clean_feed(universe, book):
    """Without faults, micro-batch size and scalar/vector path never change the
    final state. Conflation only skips intermediate states."""
    ticks = _ticks(generate_ticks(universe, TD, 4000, seed=7, fault_rate=0.0))
    states = []
    for bs, thr in ((1, 8), (7, 0), (512, 8), (4096, 10**9)):
        eng = PricingEngine(universe, TD, book=book, scalar_threshold=thr)
        eng.run(iter(ticks), bs)
        states.append(eng.state["dirty_price"].copy())
    for s in states[1:]:
        np.testing.assert_allclose(s, states[0], rtol=0, atol=1e-10, equal_nan=True)


def test_conflation_keeps_latest(universe, book):
    eng = PricingEngine(universe, TD, book=book)
    bid = universe[0].bond_id
    eng.on_batch(
        [
            Tick(1, bid, QuoteKind.YIELD, 0.051, 0.049),
            Tick(2, bid, QuoteKind.YIELD, 0.052, 0.050),
            Tick(3, bid, QuoteKind.YIELD, 0.053, 0.051),
        ]
    )
    assert eng.state["yield"][0] == pytest.approx(0.052)
    assert eng.conflated == 2 and eng.last_seq[0] == 3


def test_rejections(universe, book):
    eng = PricingEngine(universe, TD, book=book)
    b = universe[1].bond_id
    batch = [
        Tick(10, b, QuoteKind.YIELD, 0.05, 0.049),  # ok
        Tick(9, b, QuoteKind.YIELD, 0.05, 0.049),  # stale within batch
        Tick(11, "NOPE", QuoteKind.YIELD, 0.05, 0.049),
        Tick(12, b, QuoteKind.PRICE, 101.0, 100.0),  # crossed
        Tick(13, b, QuoteKind.PRICE, math.nan, math.nan),
        Tick(14, b, QuoteKind.YIELD, 3.0, 2.9),  # out of band
        (Reject.MALFORMED, "garbage"),
    ]
    eng.on_batch(batch)
    rej = eng.validator.stats.rejected
    for reason in ("STALE_SEQ", "UNKNOWN_BOND", "CROSSED", "NON_FINITE", "OUT_OF_BAND", "MALFORMED"):
        assert rej[reason] == 1, reason
    assert eng.state["yield"][1] == pytest.approx(0.0495)


def test_fat_finger_rejected_then_regime_shift_confirmed(universe, book):
    eng = PricingEngine(universe, TD, ValidationConfig(max_jump_bp=300, confirm_ticks=3), book=book)
    b = universe[2].bond_id
    eng.on_batch([Tick(1, b, QuoteKind.YIELD, 0.0505, 0.0495)])
    eng.on_batch([Tick(2, b, QuoteKind.YIELD, 0.2005, 0.1995)])  # fat finger
    assert eng.state["yield"][2] == pytest.approx(0.05)
    eng.on_batch([Tick(3, b, QuoteKind.YIELD, 0.0515, 0.0505)])  # normal tick resets the streak
    assert eng.state["yield"][2] == pytest.approx(0.051)
    for s in (4, 5, 6):  # three consistent outliers = genuine move
        eng.on_batch([Tick(s, b, QuoteKind.YIELD, 0.1205 + s * 1e-4, 0.1195 + s * 1e-4)])
    assert eng.state["yield"][2] == pytest.approx(0.1206)
    assert eng.validator.stats.rejected["JUMP"] == 3


def test_bad_first_print_does_not_anchor_forever(universe, book):
    eng = PricingEngine(universe, TD, ValidationConfig(max_jump_bp=300, confirm_ticks=3), book=book)
    b = universe[3].bond_id
    eng.on_batch([Tick(1, b, QuoteKind.YIELD, 0.4, 0.39)])  # bad first print gets in
    for s in (2, 3, 4):
        eng.on_batch([Tick(s, b, QuoteKind.YIELD, 0.0505, 0.0495)])
    assert eng.state["yield"][3] == pytest.approx(0.05)


def test_price_quotes_solved_to_consistent_yield(universe, book):
    eng = PricingEngine(universe, TD, book=book)
    i = 4
    b = universe[i]
    v = cashflow_view(b, settlement_date(b, TD))
    clean = pricing.clean_price(v, 0.0637)
    eng.on_batch([Tick(1, b.bond_id, QuoteKind.PRICE, clean - 0.05, clean + 0.05)])
    assert eng.state["clean_price"][i] == pytest.approx(clean, abs=1e-10)
    assert eng.state["dirty_price"][i] - eng.state["clean_price"][i] == pytest.approx(float(v.accrued), abs=1e-12)


def test_subset_gather_never_materializes_whole_book(universe):
    """Regression (found by the 200k-bond benchmark): pricing a small batch must
    cost O(batch flows), not O(book flows). The full-book view is built only
    when the whole book is requested, and then cached."""
    from bondengine.vectorized import _gather

    book = compile_book(universe, TD)
    rows = np.array([5, 17, 99])
    s = _gather(book, rows)
    assert book._full is None
    assert s.A.size == int(book.n_flows[rows].sum())
    _gather(book, np.arange(len(book)))
    assert book._full is not None and _gather(book, np.arange(len(book))) is book._full
