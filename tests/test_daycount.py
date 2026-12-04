from datetime import date, timedelta
from fractions import Fraction

import pytest
from conftest import ql, ql_date, ql_daycount
from hypothesis import given
from hypothesis import strategies as st

from bondengine.dates import add_months
from bondengine.daycount import DayCount, day_count, year_fraction
from bondengine.errors import ConventionError

D = date


class TestKnownValues:
    """Hand-verifiable values, including the canonical ISDA ACT/ACT example."""

    def test_isda_canonical_example(self):
        # ISDA: 1 Nov 2003 -> 1 May 2004 = 61/365 + 121/366
        yf = year_fraction("ACT/ACT ISDA", D(2003, 11, 1), D(2004, 5, 1))
        assert yf == Fraction(61, 365) + Fraction(121, 366)
        assert float(yf) == pytest.approx(0.497724380567, abs=1e-12)

    def test_icma_regular_period_is_exactly_one_over_frequency(self):
        yf = year_fraction(
            "ACT/ACT ICMA", D(2003, 11, 1), D(2004, 5, 1), ref_start=D(2003, 11, 1), ref_end=D(2004, 5, 1)
        )
        assert yf == Fraction(1, 2)

    def test_act_fixed(self):
        assert year_fraction("ACT/360", D(2003, 11, 1), D(2004, 5, 1)) == Fraction(182, 360)
        assert year_fraction("ACT/365F", D(2003, 11, 1), D(2004, 5, 1)) == Fraction(182, 365)

    @pytest.mark.parametrize(
        ("d1", "d2", "bond_basis", "euro"),
        [
            (D(2006, 8, 20), D(2007, 2, 20), 180, 180),
            (D(2007, 2, 15), D(2007, 8, 31), 196, 195),  # D2=31 kept when D1 < 30 (bond basis)
            (D(2007, 3, 31), D(2007, 8, 31), 150, 150),  # D1=31 -> 30, then D2=31 -> 30
            (D(2007, 1, 31), D(2007, 2, 28), 28, 28),
        ],
    )
    def test_thirty_360_variants(self, d1, d2, bond_basis, euro):
        assert day_count("30/360", d1, d2) == bond_basis
        assert day_count("30E/360", d1, d2) == euro

    def test_thirty_e_360_isda_february_rule(self):
        # last day of Feb counts as 30 ... unless it is the maturity date
        assert year_fraction("30E/360 ISDA", D(2007, 1, 31), D(2007, 2, 28)) == Fraction(30, 360)
        assert year_fraction("30E/360 ISDA", D(2007, 1, 31), D(2007, 2, 28), maturity=D(2007, 2, 28)) == Fraction(
            28, 360
        )

    def test_icma_short_first_stub(self):
        # 1 Feb 1999 -> 1 Jul 1999 with annual reference period 1 Jul 1998 -> 1 Jul 1999
        yf = year_fraction("ACT/ACT ICMA", D(1999, 2, 1), D(1999, 7, 1), ref_start=D(1998, 7, 1), ref_end=D(1999, 7, 1))
        assert yf == Fraction(150, 365)

    def test_icma_long_first_stub_decomposes(self):
        # 15 Aug 1999 -> 15 Jul 2000 inside notional period 15 Jul 1999 -> 15 Jul 2000 (366 days)
        yf = year_fraction(
            "ACT/ACT ICMA", D(1999, 8, 15), D(2000, 7, 15), ref_start=D(1999, 7, 15), ref_end=D(2000, 7, 15)
        )
        assert yf == Fraction(335, 366)


class TestProperties:
    @given(st.dates(), st.dates(), st.dates())
    def test_additivity_of_actual_conventions(self, a, b, c):
        for conv in ("ACT/360", "ACT/365F", "ACT/ACT ISDA"):
            assert year_fraction(conv, a, c) == year_fraction(conv, a, b) + year_fraction(conv, b, c)

    @given(st.dates(), st.dates())
    def test_antisymmetry(self, a, b):
        for conv in ("ACT/360", "ACT/365F", "ACT/ACT ISDA"):
            assert year_fraction(conv, a, b) == -year_fraction(conv, b, a)

    @given(st.dates(max_value=D(9000, 1, 1)))
    def test_zero_length(self, a):
        for conv in DayCount:
            assert year_fraction(conv, a, a) == 0

    @given(st.dates(min_value=D(1900, 1, 1), max_value=D(2100, 1, 1)))
    def test_isda_full_calendar_year_is_one(self, a):
        start = D(a.year, 1, 1)
        assert year_fraction("ACT/ACT ISDA", start, D(a.year + 1, 1, 1)) == 1

    @given(st.dates(min_value=D(1950, 1, 1), max_value=D(2090, 1, 1)), st.sampled_from([1, 3, 6, 12]))
    def test_icma_regular_periods_are_exact(self, start, months):
        end = add_months(start, months)
        yf = year_fraction("ACT/ACT ICMA", start, end, ref_start=start, ref_end=end)
        assert yf == Fraction(months, 12)


class TestQuantLibParity:
    """Exact agreement with QuantLib on randomly drawn date pairs."""

    @given(
        st.dates(min_value=D(1990, 1, 1), max_value=D(2070, 1, 1)),
        st.integers(1, 4000),
        st.sampled_from([d for d in DayCount if d is not DayCount.ACT_ACT_ICMA]),
    )
    def test_simple_conventions(self, d1, n, conv):
        d2 = d1 + timedelta(days=n)
        mat = d2 if conv is DayCount.THIRTY_E_360_ISDA else None
        mine = float(year_fraction(conv, d1, d2, maturity=mat))
        theirs = ql_daycount(conv, mat).yearFraction(ql_date(d1), ql_date(d2))
        assert mine == pytest.approx(theirs, abs=1e-15)

    @given(
        st.dates(min_value=D(1990, 1, 1), max_value=D(2060, 1, 1)),
        st.sampled_from([1, 3, 6, 12]),
        st.integers(-400, 400),
        st.integers(1, 1500),
    )
    def test_icma_with_reference_periods(self, ref_start, months, off, length):
        ref_end = add_months(ref_start, months)
        d1 = ref_start + timedelta(days=off)
        d2 = d1 + timedelta(days=length)
        if d1 > ref_end:  # long-final branch requires ref_start <= d1
            return
        if d2 > ref_end and ref_start > d1:
            return
        mine = float(year_fraction("ACT/ACT ICMA", d1, d2, ref_start=ref_start, ref_end=ref_end))
        dc = ql.ActualActual(ql.ActualActual.ISMA)
        theirs = dc.yearFraction(ql_date(d1), ql_date(d2), ql_date(ref_start), ql_date(ref_end))
        assert mine == pytest.approx(theirs, abs=1e-14)


def test_parse_aliases_and_errors():
    assert DayCount.parse("act/365") is DayCount.ACT_365F
    assert DayCount.parse("Actual/Actual ISMA") is DayCount.ACT_ACT_ICMA
    assert DayCount.parse("30/360 US") is DayCount.THIRTY_360
    with pytest.raises(ConventionError):
        DayCount.parse("BUS/252")
