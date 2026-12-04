"""Day-count conventions.

Every function returns an exact :class:`fractions.Fraction`. Day counts are
ratios of integers by definition, so keeping them rational means the
high-precision reference pricer (``reference.py``) can work in exact
arithmetic, and the float engine only rounds once, when it converts to float64.

Conventions follow the ISDA 2006 Definitions (section 4.16) and ICMA Rule 251.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from enum import StrEnum
from fractions import Fraction

from .dates import add_months, is_end_of_month, is_leap
from .errors import ConventionError


class DayCount(StrEnum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360 = "30/360"  # ISDA "Bond Basis" (US)
    THIRTY_E_360 = "30E/360"  # ISDA "Eurobond Basis"
    THIRTY_E_360_ISDA = "30E/360 ISDA"

    @classmethod
    def parse(cls, value: str | DayCount) -> DayCount:
        if isinstance(value, DayCount):
            return value
        key = value.strip().upper().replace("_", "/").replace("ACTUAL", "ACT")
        aliases = {
            "ACT/365": cls.ACT_365F,
            "ACT/365 FIXED": cls.ACT_365F,
            "ACT/ACT": cls.ACT_ACT_ICMA,
            "ACT/ACT ISMA": cls.ACT_ACT_ICMA,
            "30/360 US": cls.THIRTY_360,
            "30/360 BOND BASIS": cls.THIRTY_360,
            "30E/360 EUROBOND": cls.THIRTY_E_360,
        }
        if key in aliases:
            return aliases[key]
        for member in cls:
            if member.value == key:
                return member
        raise ConventionError(f"unknown day count convention: {value!r}")


def _act_360(d1: date, d2: date, **_: object) -> Fraction:
    return Fraction((d2 - d1).days, 360)


def _act_365f(d1: date, d2: date, **_: object) -> Fraction:
    return Fraction((d2 - d1).days, 365)


def _act_act_isda(d1: date, d2: date, **_: object) -> Fraction:
    """Days in each calendar year divided by that year's length (365 or 366)."""
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -_act_act_isda(d2, d1)
    total = Fraction(0)
    cursor = d1
    while cursor.year < d2.year:
        nxt = date(cursor.year + 1, 1, 1)
        total += Fraction((nxt - cursor).days, 366 if is_leap(cursor.year) else 365)
        cursor = nxt
    total += Fraction((d2 - cursor).days, 366 if is_leap(cursor.year) else 365)
    return total


def _thirty_360_core(y1: int, m1: int, dd1: int, y2: int, m2: int, dd2: int) -> Fraction:
    return Fraction(360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1), 360)


def _thirty_360(d1: date, d2: date, **_: object) -> Fraction:
    """30/360 Bond Basis: D1=31 -> 30; D2=31 -> 30 only if D1 is 30 or 31."""
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 == 30:
        dd2 = 30
    return _thirty_360_core(d1.year, d1.month, dd1, d2.year, d2.month, dd2)


def _thirty_e_360(d1: date, d2: date, **_: object) -> Fraction:
    """30E/360 Eurobond Basis: any 31st becomes the 30th."""
    return _thirty_360_core(d1.year, d1.month, min(d1.day, 30), d2.year, d2.month, min(d2.day, 30))


def _thirty_e_360_isda(d1: date, d2: date, *, maturity: date | None = None, **_: object) -> Fraction:
    """30E/360 ISDA: last day of month -> 30, except D2 when it is the
    termination date in February."""
    dd1 = 30 if is_end_of_month(d1) else d1.day
    if is_end_of_month(d2) and not (d2.month == 2 and maturity is not None and d2 == maturity):
        dd2 = 30
    else:
        dd2 = d2.day
    return _thirty_360_core(d1.year, d1.month, dd1, d2.year, d2.month, dd2)


def _act_act_icma(
    d1: date,
    d2: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    **_: object,
) -> Fraction:
    """ACT/ACT ICMA (Rule 251): days / (frequency x days in reference period).

    Irregular (stub) periods are decomposed into notional regular periods. The
    recursion mirrors the ISMA algorithm, so a long first coupon becomes
    "part of a notional period + one full period".
    """
    if d1 == d2:
        return Fraction(0)
    if d1 > d2:
        return -_act_act_icma(d2, d1, ref_start=ref_start, ref_end=ref_end)
    rs = ref_start or d1
    re = ref_end or d2
    months = round(12 * (re - rs).days / 365)
    if months == 0:
        rs, re, months = d1, add_months(d1, 12), 12
    period = Fraction(months, 12)

    if d2 <= re:
        if d1 >= rs:
            return period * Fraction((d2 - d1).days, (re - rs).days)
        # long first period: d1 lies before the reference start
        prev_ref = add_months(rs, -months)
        if d2 > rs:
            return _act_act_icma(d1, rs, ref_start=prev_ref, ref_end=rs) + _act_act_icma(
                rs, d2, ref_start=rs, ref_end=re
            )
        return _act_act_icma(d1, d2, ref_start=prev_ref, ref_end=rs)

    # long final period: d2 lies after the reference end
    if rs > d1:
        raise ConventionError("ACT/ACT ICMA: invalid reference period for long final stub")
    total = _act_act_icma(d1, re, ref_start=rs, ref_end=re)
    i = 0
    while True:
        new_rs = add_months(re, months * i)
        new_re = add_months(re, months * (i + 1))
        if d2 < new_re:
            break
        total += period
        i += 1
    return total + _act_act_icma(new_rs, d2, ref_start=new_rs, ref_end=new_re)


_IMPL: dict[DayCount, Callable[..., Fraction]] = {
    DayCount.ACT_360: _act_360,
    DayCount.ACT_365F: _act_365f,
    DayCount.ACT_ACT_ISDA: _act_act_isda,
    DayCount.ACT_ACT_ICMA: _act_act_icma,
    DayCount.THIRTY_360: _thirty_360,
    DayCount.THIRTY_E_360: _thirty_e_360,
    DayCount.THIRTY_E_360_ISDA: _thirty_e_360_isda,
}


def year_fraction(
    convention: DayCount | str,
    d1: date,
    d2: date,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    maturity: date | None = None,
) -> Fraction:
    """Exact year fraction between ``d1`` and ``d2`` under ``convention``.

    ``ref_start``/``ref_end`` are the coupon reference period (needed only by
    ACT/ACT ICMA). ``maturity`` is needed only by 30E/360 ISDA.
    """
    impl = _IMPL[DayCount.parse(convention)]
    return impl(d1, d2, ref_start=ref_start, ref_end=ref_end, maturity=maturity)


def day_count(convention: DayCount | str, d1: date, d2: date) -> int:
    """Day numerator used by the convention (30/360-style or actual days)."""
    conv = DayCount.parse(convention)
    if conv in (DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.THIRTY_E_360_ISDA):
        return int(year_fraction(conv, d1, d2) * 360)
    return (d2 - d1).days
