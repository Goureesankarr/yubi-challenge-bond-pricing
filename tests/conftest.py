"""Shared fixtures: QuantLib oracle adapters and Hypothesis strategies.

QuantLib (the industry-standard open-source quant library) is used only as an
independent *test oracle*. The engine itself never imports it.
"""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention, get_calendar
from bondengine.dates import add_months
from bondengine.daycount import DayCount
from bondengine.instruments import Bond

settings.register_profile(
    "ci", derandomize=True, max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile("ci")

ql = pytest.importorskip("QuantLib")

QL_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def ql_daycount(dc: DayCount, maturity: date | None = None) -> ql.DayCounter:
    if dc is DayCount.ACT_360:
        return ql.Actual360()
    if dc is DayCount.ACT_365F:
        return ql.Actual365Fixed()
    if dc is DayCount.ACT_ACT_ISDA:
        return ql.ActualActual(ql.ActualActual.ISDA)
    if dc is DayCount.ACT_ACT_ICMA:
        return ql.ActualActual(ql.ActualActual.ISMA)
    if dc is DayCount.THIRTY_360:
        return ql.Thirty360(ql.Thirty360.BondBasis)
    if dc is DayCount.THIRTY_E_360:
        return ql.Thirty360(ql.Thirty360.European)
    if dc is DayCount.THIRTY_E_360_ISDA:
        return ql.Thirty360(ql.Thirty360.ISDA, ql_date(maturity) if maturity else ql.Date())
    raise AssertionError(dc)


def ql_bond(b: Bond) -> ql.FixedRateBond:
    """QuantLib twin of a bond on a NULL calendar with unadjusted payments,
    the configuration in which both libraries' conventions coincide."""
    dc = ql_daycount(b.day_count, b.maturity_date)
    freq = QL_FREQ[b.frequency]
    sched = ql.Schedule(
        ql_date(b.issue_date),
        ql_date(b.maturity_date),
        ql.Period(freq),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        b.eom,
        ql_date(b.first_coupon_date) if b.first_coupon_date else ql.Date(),
    )
    exp = ql.Period(b.ex_coupon_days, ql.Days) if b.ex_coupon_days else ql.Period()
    return ql.FixedRateBond(
        0,
        100.0,
        sched,
        [float(b.coupon_rate)],
        dc,
        ql.Unadjusted,
        float(b.redemption),
        ql_date(b.issue_date),
        ql.NullCalendar(),
        exp,
        ql.NullCalendar(),
    )


def ql_clean(b: Bond, settle: date, y: float) -> tuple[float, float]:
    ql.Settings.instance().evaluationDate = ql_date(settle)
    bond = ql_bond(b)
    rate = ql.InterestRate(y, ql_daycount(b.day_count, b.maturity_date), ql.Compounded, QL_FREQ[b.compounding])
    return ql.BondFunctions.cleanPrice(bond, rate, ql_date(settle)), ql.BondFunctions.accruedAmount(
        bond, ql_date(settle)
    )


# ---------------------------------------------------------------- strategies
dates = st.dates(min_value=date(1995, 1, 1), max_value=date(2070, 12, 31))
day_counts = st.sampled_from(list(DayCount))


@st.composite
def null_cal_bonds(draw: st.DrawFn, allow_stub: bool = True) -> Bond:
    """Random fixed-rate bonds on a NULL calendar (QuantLib-comparable)."""
    issue = draw(st.dates(min_value=date(2000, 1, 1), max_value=date(2030, 12, 31)))
    years = draw(st.integers(1, 40))
    extra = draw(st.integers(0, 200))
    maturity = (
        issue.replace(year=issue.year + years)
        if not (issue.month == 2 and issue.day == 29)
        else date(issue.year + years, 3, 1)
    )
    maturity += timedelta(days=extra)
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    dc = draw(st.sampled_from([d for d in DayCount if d is not DayCount.THIRTY_E_360_ISDA]))
    cpn = Fraction(draw(st.integers(0, 1500)), 10000)
    first = None
    if allow_stub and draw(st.booleans()):
        # an on-cycle first coupon date chosen so the issue->first period is a long stub
        step = 12 // freq
        cands = [add_months(maturity, -k * step) for k in range(1, 12 * 41 // step)]
        cands = [c for c in cands if issue + timedelta(days=20) < c < issue + timedelta(days=500)]
        if cands and draw(st.booleans()):
            first = cands[0]
    exd = draw(st.sampled_from([0, 0, 0, 7]))
    return Bond(
        bond_id="H",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=cpn,
        frequency=freq,
        day_count=dc,
        calendar=get_calendar("NULL"),
        payment_convention=BusinessDayConvention.UNADJUSTED,
        first_coupon_date=first,
        eom=False,
        settlement_days=0,
        ex_coupon_days=exd,
    )
