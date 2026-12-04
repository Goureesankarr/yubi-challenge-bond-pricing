"""Business-day calendars and date-roll conventions.

Holidays are generated from rules (Easter algorithm, n-th weekday, observed
weekend shifts), not from hard-coded date tables. A rule-based calendar is
correct for any year, including far-future maturities, whereas a lookup table
silently goes stale. Markets whose holidays follow a lunar calendar (India)
take their rule-based fixed holidays plus an optional user-supplied holiday
file.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from functools import lru_cache

from .dates import easter_sunday, nth_weekday
from .errors import ConventionError


class BusinessDayConvention(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, value: str | BusinessDayConvention) -> BusinessDayConvention:
        if isinstance(value, BusinessDayConvention):
            return value
        key = value.strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return cls(key)
        except ValueError as exc:
            raise ConventionError(f"unknown business day convention: {value!r}") from exc


def _observed_us(d: date) -> date:
    """US federal rule: Saturday holiday -> Friday, Sunday holiday -> Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _target_holidays(year: int) -> set[date]:
    """TARGET2 (Eurozone settlement) calendar."""
    hol = {date(year, 1, 1), date(year, 12, 25)}
    if year >= 2000:
        easter = easter_sunday(year)
        hol |= {
            easter - timedelta(days=2),  # Good Friday
            easter + timedelta(days=1),  # Easter Monday
            date(year, 5, 1),  # Labour Day
            date(year, 12, 26),  # Boxing Day
        }
    if year in (1998, 1999, 2001):
        hol.add(date(year, 12, 31))
    return hol


def _us_govt_holidays(year: int) -> set[date]:
    """SIFMA-style US government bond market holidays (regular rules only;
    one-off special closures are out of scope and can be added via ``extra``)."""
    hol = {
        nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        nth_weekday(year, 2, 0, 3),  # Presidents' Day
        easter_sunday(year) - timedelta(days=2),  # Good Friday
        nth_weekday(year, 5, 0, -1),  # Memorial Day
        _observed_us(date(year, 7, 4)),  # Independence Day
        nth_weekday(year, 9, 0, 1),  # Labor Day
        nth_weekday(year, 10, 0, 2),  # Columbus Day
        _observed_us(date(year, 11, 11)),  # Veterans Day
        nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _observed_us(date(year, 12, 25)),  # Christmas
    }
    # New Year's Day: a Saturday holiday is NOT moved back into the prior year.
    ny = date(year, 1, 1)
    if ny.weekday() == 6:
        hol.add(ny + timedelta(days=1))
    elif ny.weekday() != 5:
        hol.add(ny)
    if year >= 2022:
        hol.add(_observed_us(date(year, 6, 19)))  # Juneteenth
    return hol


def _india_fixed_holidays(year: int) -> set[date]:
    """Indian national holidays with fixed Gregorian dates. Lunar-calendar
    holidays (Diwali, Holi, Eid, ...) vary by year and must be supplied via
    ``extra`` (e.g. loaded from the exchange's published holiday list)."""
    return {
        date(year, 1, 26),  # Republic Day
        date(year, 5, 1),  # Maharashtra Day (NSE/BSE settlement holiday)
        date(year, 8, 15),  # Independence Day
        date(year, 10, 2),  # Gandhi Jayanti
        date(year, 12, 25),  # Christmas
    }


_RULES = {
    "TARGET": _target_holidays,
    "US_GOVT": _us_govt_holidays,
    "INDIA": _india_fixed_holidays,
    "WEEKENDS": lambda year: set(),
}


@dataclass(frozen=True)
class Calendar:
    """A business-day calendar: weekends plus rule-generated holidays plus
    optional extra (user-supplied) holidays."""

    name: str
    extra: frozenset[date] = field(default_factory=frozenset)
    weekends: bool = True

    def __post_init__(self) -> None:
        if self.name not in _RULES and self.name != "NULL":
            raise ConventionError(f"unknown calendar: {self.name!r}")

    def is_holiday(self, d: date) -> bool:
        if self.name == "NULL":
            return False
        if self.weekends and d.weekday() >= 5:
            return True
        return d in _holidays_for(self.name, d.year) or d in self.extra

    def is_business_day(self, d: date) -> bool:
        return not self.is_holiday(d)

    def adjust(self, d: date, convention: BusinessDayConvention | str) -> date:
        conv = BusinessDayConvention.parse(convention)
        if conv is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if conv in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            out = self._roll(d, +1)
            if conv is BusinessDayConvention.MODIFIED_FOLLOWING and out.month != d.month:
                out = self._roll(d, -1)
            return out
        out = self._roll(d, -1)
        if conv is BusinessDayConvention.MODIFIED_PRECEDING and out.month != d.month:
            out = self._roll(d, +1)
        return out

    def _roll(self, d: date, step: int) -> date:
        delta = timedelta(days=step)
        while self.is_holiday(d):
            d += delta
        return d

    def advance(self, d: date, business_days: int) -> date:
        """Move ``business_days`` good days forward (or back if negative)."""
        if business_days == 0:
            return self.adjust(d, BusinessDayConvention.FOLLOWING)
        step = 1 if business_days > 0 else -1
        remaining = abs(business_days)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d

    def business_days_between(self, d1: date, d2: date) -> int:
        """Count of business days in (d1, d2]."""
        n, cursor = 0, d1
        while cursor < d2:
            cursor += timedelta(days=1)
            if self.is_business_day(cursor):
                n += 1
        return n


@lru_cache(maxsize=4096)
def _holidays_for(name: str, year: int) -> frozenset[date]:
    return frozenset(_RULES[name](year))


def get_calendar(name: str, extra: Iterable[date] = ()) -> Calendar:
    key = name.strip().upper()
    return Calendar(name=key, extra=frozenset(extra), weekends=key != "NULL")
