from datetime import date
from fractions import Fraction

import pytest

from bondengine.calendars import BusinessDayConvention, get_calendar
from bondengine.daycount import DayCount
from bondengine.errors import PricingError, TermSheetError
from bondengine.instruments import Bond, to_fraction
from bondengine.schedule import build_periods, unadjusted_dates

D = date


def mk(**kw) -> Bond:
    base = dict(
        bond_id="S",
        issue_date=D(2020, 5, 15),
        maturity_date=D(2030, 5, 15),
        coupon_rate=Fraction(5, 100),
        frequency=2,
        day_count=DayCount.ACT_ACT_ICMA,
    )
    base.update(kw)
    return Bond(**base)


def test_regular_backward_schedule():
    ds = unadjusted_dates(mk())
    assert ds[0] == D(2020, 5, 15) and ds[-1] == D(2030, 5, 15) and len(ds) == 21
    assert all(p.regular for p in build_periods(mk()))


def test_end_of_month_rule():
    ds = unadjusted_dates(mk(issue_date=D(2020, 2, 29), maturity_date=D(2030, 2, 28), eom=True))
    assert D(2029, 8, 31) in ds and D(2026, 2, 28) in ds
    ds2 = unadjusted_dates(mk(issue_date=D(2020, 2, 29), maturity_date=D(2030, 2, 28), eom=False))
    assert D(2029, 8, 28) in ds2


def test_short_front_stub_has_notional_reference_period():
    ps = build_periods(mk(issue_date=D(2020, 7, 1)))
    first = ps[0]
    assert not first.regular and first.ref_start == D(2020, 5, 15) and first.accrual_end == D(2020, 11, 15)
    assert first.accrual_fraction < Fraction(1, 2)


def test_long_front_stub_with_first_coupon_date():
    ps = build_periods(mk(issue_date=D(2020, 1, 3), first_coupon_date=D(2020, 11, 15)))
    assert ps[0].accrual_end == D(2020, 11, 15) and ps[0].accrual_fraction > Fraction(1, 2)
    assert all(p.regular for p in ps[1:])


def test_payment_dates_roll_but_accrual_does_not():
    b = mk(
        issue_date=D(2021, 1, 31),
        maturity_date=D(2026, 1, 31),
        calendar=get_calendar("WEEKENDS"),
        payment_convention=BusinessDayConvention.FOLLOWING,
    )
    last = build_periods(b)[-1]
    assert last.accrual_end == D(2026, 1, 31) and last.payment_date == D(2026, 2, 2)


def test_amortizing_principal_sums_to_face_and_reduces_coupons():
    b = mk(amortization=((D(2025, 5, 15), Fraction(1, 4)), (D(2027, 5, 15), Fraction(1, 4))))
    ps = build_periods(b)
    assert sum(p.principal for p in ps) == 100
    by_end = {p.accrual_end: p for p in ps}
    assert by_end[D(2025, 11, 15)].notional == 75 and by_end[D(2027, 11, 15)].notional == 50
    assert by_end[D(2027, 11, 15)].coupon == Fraction(50) * Fraction(5, 100) / 2


def test_amortization_off_schedule_rejected():
    with pytest.raises(TermSheetError):
        build_periods(mk(amortization=((D(2025, 6, 1), Fraction(1, 4)),)))


def test_zero_coupon_schedule():
    ps = build_periods(mk(frequency=0, coupon_rate=Fraction(0)))
    assert len(ps) == 1 and ps[0].coupon == 0 and ps[0].principal == 100


@pytest.mark.parametrize(
    "kw",
    [
        dict(maturity_date=D(2019, 1, 1)),
        dict(frequency=3),
        dict(coupon_rate=Fraction(-1, 100)),
        dict(coupon_rate=Fraction(1)),
        dict(frequency=0),
        dict(redemption=Fraction(0)),
        dict(settlement_days=-1),
        dict(first_coupon_date=D(2031, 1, 1)),
        dict(amortization=((D(2025, 5, 15), Fraction(1)),)),
        dict(amortization=((D(2025, 5, 15), Fraction(1, 4)), (D(2025, 5, 15), Fraction(1, 4)))),
        dict(yield_frequency=3),
        dict(bond_id=""),
    ],
)
def test_term_sheet_validation(kw):
    with pytest.raises(TermSheetError):
        mk(**kw)


def test_from_mapping_parses_strings_exactly():
    b = Bond.from_mapping(
        {
            "bond_id": "X",
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "coupon_pct": "7.18",
            "frequency": "2",
            "day_count": "30/360",
            "calendar": "india",
            "amortization": "2027-01-15:0.5",
        }
    )
    assert b.coupon_rate == Fraction(718, 10000)
    assert b.calendar.name == "INDIA" and b.amortization == ((D(2027, 1, 15), Fraction(1, 2)),)


def test_from_mapping_missing_field():
    with pytest.raises(TermSheetError):
        Bond.from_mapping({"bond_id": "X", "issue_date": "2024-01-15"})


def test_to_fraction_avoids_binary_float_error():
    assert to_fraction(0.1) == Fraction(1, 10)
    assert to_fraction("0.0718") == Fraction(718, 10000)


def test_settlement_after_last_payment_raises():
    from bondengine.cashflows import cashflow_view

    with pytest.raises(PricingError):
        cashflow_view(mk(), D(2030, 5, 15))
