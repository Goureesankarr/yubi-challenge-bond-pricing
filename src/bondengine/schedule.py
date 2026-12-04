"""Coupon schedule and cash-flow generation.

Schedules are generated *backward* from maturity (the market standard for
bonds), so any irregular period is a front stub. When a ``first_coupon_date``
is given, regular dates are generated back from maturity to that date, and
the period from issue to the first coupon is the (short or long) stub.

Accrual periods use unadjusted dates; payment dates are rolled with the
bond's business-day convention and calendar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache

from .dates import add_months
from .daycount import year_fraction
from .instruments import Bond


@dataclass(frozen=True)
class Period:
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    regular: bool
    accrual_fraction: Fraction  # year fraction of the full accrual period
    notional: Fraction  # outstanding face (per 100 original) during the period
    coupon: Fraction  # coupon amount per 100 original face
    principal: Fraction  # principal repaid on payment_date per 100 original face

    @property
    def amount(self) -> Fraction:
        return self.coupon + self.principal


def unadjusted_dates(bond: Bond) -> list[date]:
    """Schedule dates [issue, c1, c2, ..., maturity] (unadjusted)."""
    if bond.frequency == 0:
        return [bond.issue_date, bond.maturity_date]
    step = bond.months_per_period
    boundary = bond.first_coupon_date or bond.issue_date
    out = [bond.maturity_date]
    i = 1
    while True:
        d = add_months(bond.maturity_date, -step * i, eom=bond.eom)
        if d <= boundary:
            break
        out.append(d)
        i += 1
    if bond.first_coupon_date is not None and bond.first_coupon_date != out[-1]:
        out.append(bond.first_coupon_date)
    out.append(bond.issue_date)
    out.reverse()
    return out


def _ref_period(bond: Bond, start: date, end: date, is_first: bool) -> tuple[date, date, bool]:
    """Reference (notional regular) period for ACT/ACT ICMA, and regularity."""
    if bond.frequency == 0:
        return add_months(end, -12), end, False
    step = bond.months_per_period
    notional_start = add_months(end, -step, eom=bond.eom)
    if notional_start == start:
        return start, end, True
    if is_first:
        return notional_start, end, False
    # irregular interior/final periods can only arise from explicit first_coupon
    # dates landing off-cycle; anchor the reference period at the period start
    return start, add_months(start, step, eom=bond.eom), False


@lru_cache(maxsize=65536)
def build_periods(bond: Bond) -> tuple[Period, ...]:
    """Full cash-flow schedule from issue to maturity (cached per bond)."""
    dates = unadjusted_dates(bond)
    amort = dict(bond.amortization)
    outstanding = Fraction(100)
    periods: list[Period] = []
    for idx in range(len(dates) - 1):
        start, end = dates[idx], dates[idx + 1]
        ref_s, ref_e, regular = _ref_period(bond, start, end, idx == 0)
        yf = year_fraction(bond.day_count, start, end, ref_start=ref_s, ref_end=ref_e, maturity=bond.maturity_date)
        coupon = outstanding * bond.coupon_rate * yf
        if end == bond.maturity_date:
            principal = outstanding * bond.redemption / 100
        else:
            principal = amort.pop(end, Fraction(0)) * 100
        periods.append(
            Period(
                accrual_start=start,
                accrual_end=end,
                payment_date=bond.calendar.adjust(end, bond.payment_convention),
                ref_start=ref_s,
                ref_end=ref_e,
                regular=regular,
                accrual_fraction=yf,
                notional=outstanding,
                coupon=coupon,
                principal=principal,
            )
        )
        outstanding -= principal if end != bond.maturity_date else outstanding
    if amort:
        from .errors import TermSheetError

        bad = ", ".join(d.isoformat() for d in sorted(amort))
        raise TermSheetError(f"{bond.bond_id}: amortization dates not on coupon schedule: {bad}")
    return tuple(periods)
