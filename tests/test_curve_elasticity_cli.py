import json
import math
from datetime import date
from fractions import Fraction

import numpy as np
import pytest

from bondengine import pricing
from bondengine.calendars import get_calendar
from bondengine.cashflows import cashflow_view
from bondengine.cli import main
from bondengine.curve import (
    ZeroCurve,
    bootstrap,
    dirty_from_curve,
    effective_duration,
    key_rate_durations,
    z_spread,
)
from bondengine.datagen import generate_bids, generate_ticks, random_universe, write_bonds, write_ticks
from bondengine.daycount import DayCount
from bondengine.elasticity import Bid, clear_auction, estimate_loglog
from bondengine.errors import PricingError
from bondengine.instruments import Bond

TD = date(2026, 12, 4)


def bond(i: int, years: int, cpn: str) -> Bond:
    return Bond(
        f"B{i}",
        date(2024, 12, 4),
        date(2024 + years, 12, 4),
        Fraction(cpn),
        2,
        DayCount.ACT_ACT_ICMA,
        get_calendar("NULL"),
        settlement_days=0,
    )


# ---------------------------------------------------------------- curve
def test_bootstrap_reprices_every_instrument():
    inst = [
        (bond(i, y, c), px)
        for i, (y, c, px) in enumerate(
            [(3, "0.04", 99.8), (5, "0.042", 99.1), (7, "0.045", 98.7), (12, "0.047", 97.9), (32, "0.05", 96.0)]
        )
    ]
    curve = bootstrap(TD, inst, TD)
    for b, px in inst:
        v = cashflow_view(b, TD)
        assert dirty_from_curve(v, curve) - float(v.accrued) == pytest.approx(px, abs=1e-9)


def test_flat_curve_closed_form_and_z_spread_recovery():
    curve = ZeroCurve(TD, (1.0, 30.0), (0.03, 0.03))
    b = Bond("Z", date(2020, 1, 1), date(2036, 12, 4), Fraction(0), 0, DayCount.ACT_365F, get_calendar("NULL"))
    v = cashflow_view(b, TD)
    t = (b.maturity_date - TD).days / 365
    assert dirty_from_curve(v, curve) == pytest.approx(100 * math.exp(-0.03 * t), rel=1e-13)
    target = dirty_from_curve(v, curve, 0.0125)
    assert z_spread(v, curve, target) == pytest.approx(0.0125, abs=1e-12)


def test_key_rate_durations_sum_to_effective_duration():
    curve = ZeroCurve(TD, (0.5, 1, 2, 5, 10, 30), (0.03, 0.032, 0.035, 0.038, 0.041, 0.045))
    v = cashflow_view(bond(0, 20, "0.05"), TD)
    # equal to first order; 1bp central differences leave an O(h^2) third-derivative residue
    assert sum(key_rate_durations(v, curve)) == pytest.approx(effective_duration(v, curve), rel=1e-5)
    # shrinking the bump shrinks the residue quadratically
    gap = [abs(sum(key_rate_durations(v, curve, bp)) - effective_duration(v, curve, bp)) for bp in (1.0, 0.1)]
    assert gap[1] < gap[0] / 50


def test_curve_validation():
    with pytest.raises(PricingError):
        ZeroCurve(TD, (2.0, 1.0), (0.01, 0.02))
    with pytest.raises(PricingError):
        ZeroCurve(TD, (), ())


# ---------------------------------------------------------------- elasticity
def test_auction_recovers_known_semi_elasticity():
    v = cashflow_view(bond(0, 10, "0.07"), TD)
    for s in (20.0, 60.0, 150.0):
        bids = generate_bids(2000, 0.07, s, 10_000.0, seed=3)
        res = clear_auction(bids, 6_000.0, v)
        assert res.yield_semi_elasticity == pytest.approx(s, rel=0.05)
        d_mod = pricing.risk(v, res.clearing_yield).modified_duration
        assert res.price_elasticity == pytest.approx(-res.yield_semi_elasticity / d_mod, rel=1e-12)
        assert 0 < res.pro_rata_at_margin <= 1 and res.bid_to_cover >= 1


def test_auction_allocation_math():
    v = cashflow_view(bond(0, 10, "0.07"), TD)
    bids = [Bid("a", 0.060, 400), Bid("b", 0.061, 400), Bid("c", 0.062, 400), Bid("d", 0.062, 400)]
    res = clear_auction(bids, 1000, v)
    assert res.clearing_yield == 0.062 and res.pro_rata_at_margin == pytest.approx(0.25)
    with pytest.raises(PricingError):
        clear_auction(bids, 5000, v)


def test_loglog_recovers_elasticity_with_honest_interval():
    rng = np.random.default_rng(0)
    covered = 0
    for k in range(20):
        p = 100 * np.exp(rng.normal(0, 0.05, 300))
        q = 500 * (p / 100) ** -2.5 * np.exp(rng.normal(0, 0.2, 300))
        est = estimate_loglog(p, q, n_boot=500, seed=k)
        covered += est.ci_low <= -2.5 <= est.ci_high
    assert covered >= 16  # ~95% nominal coverage, allow sampling slack


def test_loglog_degenerate_input():
    with pytest.raises(PricingError):
        estimate_loglog([100, 100, 100], [1, 2, 3])


# ---------------------------------------------------------------- CLI end to end
def test_cli_run_end_to_end_is_deterministic(tmp_path):
    bonds = random_universe(120, TD, seed=314)
    write_bonds(tmp_path / "bonds.csv", bonds)
    write_ticks(tmp_path / "ticks.csv", generate_ticks(bonds, TD, 4000, seed=315))
    hashes = []
    for run in ("a", "b"):
        out = tmp_path / run
        rc = main(
            [
                "run",
                "--universe",
                str(tmp_path / "bonds.csv"),
                "--ticks",
                str(tmp_path / "ticks.csv"),
                "--holidays",
                "",
                "--out",
                str(out),
                "--no-bench",
            ]
        )
        assert rc == 0
        rep = json.loads((out / "report.json").read_text())
        assert all(c["passed"] for c in rep["audit"])
        assert (out / "report.html").stat().st_size > 5000
        hashes.append(rep["run"]["prices_sha256"])
    assert hashes[0] == hashes[1]


def test_cli_price_command(tmp_path, capsys):
    write_bonds(tmp_path / "b.csv", [bond(0, 10, "0.05")])
    assert (
        main(["price", "B0", "--universe", str(tmp_path / "b.csv"), "--yield", "0.05", "--settlement", "2026-12-04"])
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["clean_price"] == pytest.approx(100.0, abs=1e-10)
    assert main(["price", "NOPE", "--universe", str(tmp_path / "b.csv"), "--yield", "0.05"]) == 1


def test_benchmark_smoke():
    from bondengine.bench import run_benchmarks

    res = run_benchmarks(TD, n_bonds=150, n_ticks=1500, seed=1)
    assert res["yield_solve"]["converged_pct"] == 100.0
    assert res["yield_solve"]["max_abs_yield_error"] < 1e-12
    assert set(res["streaming"]) == {"1", "64", "512", "4096"}
