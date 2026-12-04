import math
from datetime import date, timedelta
from fractions import Fraction

import pytest
from conftest import null_cal_bonds, ql_clean
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine import pricing
from bondengine.calendars import BusinessDayConvention, get_calendar
from bondengine.cashflows import cashflow_view
from bondengine.daycount import DayCount
from bondengine.errors import PricingError
from bondengine.instruments import Bond
from bondengine.reference import reference_clean, reference_dirty

D = date


def mk(**kw) -> Bond:
    base = dict(
        bond_id="T",
        issue_date=D(2020, 5, 15),
        maturity_date=D(2030, 5, 15),
        coupon_rate=Fraction(45, 1000),
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
        calendar=get_calendar("NULL"),
        payment_convention=BusinessDayConvention.UNADJUSTED,
        settlement_days=0,
    )
    base.update(kw)
    return Bond(**base)


def settle_between(b: Bond, frac: float) -> date:
    span = (b.maturity_date - b.issue_date).days
    return b.issue_date + timedelta(days=max(0, min(span - 1, int(span * frac))))


# ------------------------------------------------------------ oracle parity
@given(null_cal_bonds(), st.floats(0.0, 0.999), st.floats(-0.02, 0.25))
def test_clean_price_and_accrued_match_quantlib(bond, frac, y):
    settle = settle_between(bond, frac)
    v = cashflow_view(bond, settle)
    # Deliberate deviation: when a stub is shorter than the ex-coupon window, the
    # bond can already be ex at accrual start. QuantLib returns accrued = 0 there.
    # We return the economically correct rebate -c*yf(settle, accrual_end). See
    # test_ex_coupon_at_accrual_start_rebates_full_period.
    assume(not (v.ex_coupon and settle <= v.current_period.accrual_start))
    mine, theirs = pricing.clean_price(v, y), ql_clean(bond, settle, y)
    assert mine == pytest.approx(theirs[0], abs=1e-9)
    assert float(v.accrued) == pytest.approx(theirs[1], abs=1e-11)


@given(null_cal_bonds(), st.floats(0.0, 0.999), st.floats(-0.02, 0.25))
def test_float_engine_matches_50_digit_reference(bond, frac, y):
    v = cashflow_view(bond, settle_between(bond, frac))
    assert pricing.clean_price(v, y) == pytest.approx(float(reference_clean(v, y)), abs=1e-10)


# ------------------------------------------------------------ invariants
@given(null_cal_bonds(), st.floats(0.0, 0.999), st.floats(-0.03, 0.40))
def test_price_yield_round_trip(bond, frac, y):
    v = cashflow_view(bond, settle_between(bond, frac))
    p = pricing.dirty_price(v, y)
    assert pricing.yield_from_dirty(v, p) == pytest.approx(y, abs=1e-12)


@given(null_cal_bonds(), st.floats(0.0, 0.999), st.floats(-0.02, 0.30))
def test_monotone_decreasing_and_convex(bond, frac, y):
    v = cashflow_view(bond, settle_between(bond, frac))
    assume(max(v.times) > Fraction(1, 365))
    h = 1e-3
    lo, mid, hi = (pricing.dirty_price(v, y + d) for d in (-h, 0.0, h))
    assert lo > mid > hi
    assert lo + hi - 2 * mid > 0


@given(null_cal_bonds(), st.floats(0.0, 0.999), st.floats(-0.01, 0.25))
def test_analytic_risk_matches_finite_differences(bond, frac, y):
    v = cashflow_view(bond, settle_between(bond, frac))
    r = pricing.risk(v, y)
    h = 1e-5
    up, dn = pricing.dirty_price(v, y + h), pricing.dirty_price(v, y - h)
    fd_dur = -(up - dn) / (2 * h * r.dirty_price)
    fd_cvx = (up + dn - 2 * r.dirty_price) / (h * h * r.dirty_price)
    assert r.modified_duration == pytest.approx(fd_dur, rel=1e-6, abs=1e-9)
    assert r.convexity == pytest.approx(fd_cvx, rel=1e-3, abs=1e-3)
    assert r.macaulay_duration == pytest.approx(r.modified_duration * (1 + y / bond.compounding), rel=1e-12)
    assert r.dirty_price == pytest.approx(r.clean_price + r.accrued, abs=1e-12)


@given(null_cal_bonds(allow_stub=False))
def test_accrued_is_zero_on_coupon_dates_and_bounded(bond):
    from bondengine.schedule import build_periods

    for p in build_periods(bond)[:-1]:
        v = cashflow_view(bond, p.accrual_end)
        assert v.accrued == 0 and not v.ex_coupon
    mid = cashflow_view(bond, settle_between(bond, 0.5))
    coupon = mid.current_period.coupon * 100 / mid.outstanding
    assert -coupon <= mid.accrued <= coupon


# ------------------------------------------------------------ closed forms
@pytest.mark.parametrize("dc", [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360, DayCount.THIRTY_E_360])
def test_par_bond_on_coupon_date_prices_at_par(dc):
    b = mk(day_count=dc)
    v = cashflow_view(b, D(2026, 11, 15))
    assert pricing.clean_price(v, 0.045) == pytest.approx(100.0, abs=1e-11)


def test_zero_coupon_closed_form():
    b = mk(coupon_rate=Fraction(0), frequency=0, day_count=DayCount.ACT_365F)
    settle = D(2026, 12, 4)
    v = cashflow_view(b, settle)
    t = (b.maturity_date - settle).days / 365
    assert pricing.dirty_price(v, 0.06) == pytest.approx(100 / 1.06**t, abs=1e-12)
    assert v.accrued == 0


def test_premium_redemption_and_negative_yield():
    b = mk(redemption=Fraction(102))
    v = cashflow_view(b, D(2026, 12, 4))
    assert v.amounts[-1] == Fraction(102) + Fraction(45, 1000) * 100 / 2
    assert pricing.clean_price(v, -0.005) > 100


def test_ex_coupon_accrued_is_negative_and_coupon_dropped():
    b = mk(ex_coupon_days=7)
    cum = cashflow_view(b, D(2026, 11, 7))
    ex = cashflow_view(b, D(2026, 11, 9))
    assert not cum.ex_coupon and cum.accrued > 0
    assert ex.ex_coupon and ex.accrued < 0
    assert len(ex.amounts) == len(cum.amounts) - 1
    # dirty price drops by ~ one discounted coupon across the ex-date, clean stays smooth
    y = 0.04
    assert pricing.clean_price(cum, y) == pytest.approx(pricing.clean_price(ex, y), abs=0.01)


def test_one_day_to_maturity():
    b = mk()
    v = cashflow_view(b, D(2030, 5, 14))
    p = pricing.dirty_price(v, 0.05)
    assert p == pytest.approx(102.25 / (1 + 0.025) ** (2 * float(v.times[0])), abs=1e-12)
    assert pricing.yield_from_dirty(v, p) == pytest.approx(0.05, abs=1e-10)


def test_extreme_yields_are_solvable():
    v = cashflow_view(mk(maturity_date=D(2060, 5, 15)), D(2026, 12, 4))
    for y in (-0.019, 0.0, 0.5, 1.5):
        assert pricing.yield_from_dirty(v, pricing.dirty_price(v, y)) == pytest.approx(y, abs=1e-11)


@pytest.mark.parametrize("settle", [D(2019, 1, 1), D(2030, 5, 15), D(2031, 1, 1)])
def test_settlement_outside_life_raises(settle):
    with pytest.raises(PricingError):
        cashflow_view(mk(), settle)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_unsolvable_targets_raise(bad):
    v = cashflow_view(mk(), D(2026, 12, 4))
    with pytest.raises(PricingError):
        pricing.yield_from_dirty(v, bad)


def test_yield_domain_enforced():
    v = cashflow_view(mk(), D(2026, 12, 4))
    with pytest.raises(PricingError):
        pricing.dirty_price(v, -2.0)  # (1 + y/2) <= 0
    with pytest.raises(PricingError):
        pricing.dirty_price(v, math.nan)


def test_reference_is_deterministic_and_precise():
    v = cashflow_view(mk(), D(2026, 12, 4))
    a, b = reference_dirty(v, 0.0412), reference_dirty(v, 0.0412)
    assert a == b and len(str(a).replace(".", "")) >= 45


def test_ex_coupon_at_accrual_start_rebates_full_period():
    """Found by the QuantLib property test: a 1-day first stub with a 7-day
    ex-coupon window is already ex at issue. The buyer gets no coupon for a
    period it fully owns, so accrued must be minus the whole period's coupon."""
    b = mk(
        issue_date=D(2000, 1, 1),
        maturity_date=D(2001, 1, 2),
        frequency=1,
        day_count=DayCount.ACT_360,
        coupon_rate=Fraction(1, 100),
        ex_coupon_days=7,
    )
    v = cashflow_view(b, D(2000, 1, 1))
    assert v.ex_coupon
    assert v.accrued == -Fraction(1, 100) * 100 * Fraction(1, 360)
