"""Calendar arithmetic primitives (pure functions on ``datetime.date``)."""

from __future__ import annotations

import calendar as _cal
from datetime import date, timedelta


def is_leap(year: int) -> bool:
    return _cal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return _cal.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def end_of_month(d: date) -> date:
    return d.replace(day=days_in_month(d.year, d.month))


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by a whole number of months.

    The day is clamped to the target month's length (31 Jan + 1M = 28/29 Feb).
    With ``eom=True`` and ``d`` on the last day of its month, the result is
    forced to the last day of the target month (30 Apr + 1M = 31 May), which is
    the end-of-month rule bond schedules rely on.
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    dim = days_in_month(year, month)
    if eom and is_end_of_month(d):
        return date(year, month, dim)
    return date(year, month, min(d.day, dim))


def easter_sunday(year: int) -> date:
    """Gregorian Easter (Anonymous Gregorian / Meeus-Jones-Butcher algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return date(year, month, day + 1)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th ``weekday`` (Mon=0) of a month; ``n=-1`` means the last one."""
    if n > 0:
        first = date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + timedelta(days=offset + 7 * (n - 1))
    last = date(year, month, days_in_month(year, month))
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)
