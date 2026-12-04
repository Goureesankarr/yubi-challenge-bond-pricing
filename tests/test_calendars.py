from datetime import date, timedelta

import pytest
from conftest import ql, ql_date
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention as BDC
from bondengine.calendars import get_calendar
from bondengine.dates import add_months, easter_sunday
from bondengine.errors import ConventionError

D = date


@pytest.mark.parametrize(
    ("year", "easter"),
    [
        (2000, D(2000, 4, 23)),
        (2019, D(2019, 4, 21)),
        (2024, D(2024, 3, 31)),
        (2025, D(2025, 4, 20)),
        (2026, D(2026, 4, 5)),
        (2038, D(2038, 4, 25)),
        (2285, D(2285, 3, 22)),
    ],
)
def test_easter(year, easter):
    assert easter_sunday(year) == easter


def test_target_matches_quantlib_every_day_2000_2060():
    mine = get_calendar("TARGET")
    theirs = ql.TARGET()
    d = D(2000, 1, 1)
    while d < D(2061, 1, 1):
        assert mine.is_business_day(d) == theirs.isBusinessDay(ql_date(d)), d
        d += timedelta(days=1)


@pytest.mark.parametrize(
    "holiday",
    [
        D(2026, 11, 26),  # Thanksgiving
        D(2026, 6, 19),  # Juneteenth (Friday)
        D(2026, 7, 3),  # July 4th on Saturday -> observed Friday
        D(2027, 12, 24),  # Christmas on Saturday -> observed Friday
        D(2026, 4, 3),  # Good Friday
        D(2026, 1, 19),  # MLK day
        D(2026, 5, 25),
    ],  # Memorial day
)
def test_us_govt_holidays(holiday):
    assert get_calendar("US_GOVT").is_holiday(holiday)


def test_us_new_year_on_saturday_not_moved_into_prior_year():
    cal = get_calendar("US_GOVT")
    assert cal.is_business_day(D(2021, 12, 31))  # 1 Jan 2022 was a Saturday
    assert cal.is_holiday(D(2023, 1, 2))  # 1 Jan 2023 was a Sunday -> Monday


def test_india_fixed_and_extra_holidays():
    extra = D(2026, 11, 9)
    cal = get_calendar("INDIA", [extra])
    assert cal.is_holiday(D(2026, 1, 26)) and cal.is_holiday(D(2026, 8, 15)) and cal.is_holiday(extra)
    assert cal.is_business_day(D(2026, 11, 10))


def test_roll_conventions():
    cal = get_calendar("WEEKENDS")
    sat = D(2026, 1, 31)  # Saturday, month end
    assert cal.adjust(sat, BDC.FOLLOWING) == D(2026, 2, 2)
    assert cal.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2026, 1, 30)
    assert cal.adjust(sat, BDC.PRECEDING) == D(2026, 1, 30)
    assert cal.adjust(D(2026, 2, 1), BDC.MODIFIED_PRECEDING) == D(2026, 2, 2)
    assert cal.adjust(sat, BDC.UNADJUSTED) == sat


@given(st.dates(min_value=D(1990, 1, 1), max_value=D(2080, 1, 1)), st.sampled_from(list(BDC)))
def test_adjusted_date_is_business_day_and_close(d, conv):
    cal = get_calendar("TARGET")
    out = cal.adjust(d, conv)
    if conv is not BDC.UNADJUSTED:
        assert cal.is_business_day(out)
        assert abs((out - d).days) <= 7
    if conv in (BDC.MODIFIED_FOLLOWING, BDC.MODIFIED_PRECEDING):
        assert out.month == d.month


@given(st.dates(min_value=D(1990, 1, 1), max_value=D(2080, 1, 1)), st.integers(-30, 30))
def test_advance_counts_business_days(d, n):
    cal = get_calendar("US_GOVT")
    out = cal.advance(d, n)
    assert cal.is_business_day(out)
    if n > 0:
        assert cal.business_days_between(d, out) == n


def test_add_months_eom_rule():
    assert add_months(D(2026, 1, 31), 1) == D(2026, 2, 28)
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2026, 4, 30), 1, eom=True) == D(2026, 5, 31)
    assert add_months(D(2026, 4, 30), 1, eom=False) == D(2026, 5, 30)
    assert add_months(D(2026, 2, 28), -6, eom=True) == D(2025, 8, 31)


def test_unknown_calendar():
    with pytest.raises(ConventionError):
        get_calendar("MARS")
