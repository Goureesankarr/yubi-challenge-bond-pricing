"""Settlement-date view of a bond: the remaining cash flows, their discount
times, and accrued interest, all exact (``Fraction``).

Discounting follows the ICMA "street" convention: the time to each cash flow
is measured in the bond's own day count over its *scheduled* (unadjusted)
coupon dates. For the current period,

    t_c = yf(period) - yf(accrual_start, settlement)

and each later cash flow adds one full period's year fraction. With
compounding frequency m, the discount exponent is ``e = m * t``. Under ACT/ACT
ICMA this reduces to the textbook ``w + k`` (w = fraction of the current
period remaining).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache

from .daycount import year_fraction
from .errors import PricingError
from .instruments import Bond
from .schedule import Period, build_periods


@dataclass(frozen=True)
class CashflowView:
    bond_id: str
    settlement: date
    compounding: int
    dates: tuple[date, ...]  # scheduled (accrual-end) date of each flow
    payment_dates: tuple[date, ...]
    amounts: tuple[Fraction, ...]  # per 100 outstanding face
    times: tuple[Fraction, ...]  # years from settlement (bond day count)
    accrued: Fraction  # per 100 outstanding face (negative when ex-coupon)
    outstanding: Fraction  # outstanding face per 100 original
    ex_coupon: bool
    current_period: Period

    @property
    def exponents(self) -> tuple[Fraction, ...]:
        return tuple(t * self.compounding for t in self.times)

    def float_arrays(self) -> tuple[list[float], list[float]]:
        return [float(a) for a in self.amounts], [float(t * self.compounding) for t in self.times]


def settlement_date(bond: Bond, trade_date: date) -> date:
    """Trade date + ``settlement_days`` business days on the bond's calendar."""
    return bond.calendar.advance(trade_date, bond.settlement_days)


@lru_cache(maxsize=262144)
def cashflow_view(bond: Bond, settlement: date) -> CashflowView:
    if settlement < bond.issue_date:
        raise PricingError(f"{bond.bond_id}: settlement {settlement} precedes issue {bond.issue_date}")
    periods = build_periods(bond)
    live = [i for i, p in enumerate(periods) if p.payment_date > settlement]
    if not live:
        raise PricingError(f"{bond.bond_id}: no cash flows remain after settlement {settlement}")
    c = live[0]
    cur = periods[c]
    dc, mat = bond.day_count, bond.maturity_date

    def yf(a: date, b: date) -> Fraction:
        return year_fraction(dc, a, b, ref_start=cur.ref_start, ref_end=cur.ref_end, maturity=mat)

    ex = False
    if bond.ex_coupon_days > 0 and cur.coupon != 0:
        ex_date = bond.calendar.advance(cur.payment_date, -bond.ex_coupon_days)
        ex = settlement >= ex_date

    if ex:
        accrued_abs = -cur.notional * bond.coupon_rate * yf(settlement, cur.accrual_end)
    elif settlement > cur.accrual_start:
        accrued_abs = cur.notional * bond.coupon_rate * yf(cur.accrual_start, settlement)
    else:
        accrued_abs = Fraction(0)

    if bond.frequency == 0:
        t0 = year_fraction(dc, settlement, mat, ref_start=cur.ref_start, ref_end=cur.ref_end, maturity=mat)
    else:
        t0 = cur.accrual_fraction - yf(cur.accrual_start, settlement)

    scale = Fraction(100) / cur.notional  # per 100 outstanding
    dates, pays, amounts, times = [], [], [], []
    t = t0
    for j in range(c, len(periods)):
        p = periods[j]
        if j > c:
            t += p.accrual_fraction
        amount = p.principal + (Fraction(0) if (j == c and ex) else p.coupon)
        if amount == 0:
            continue
        dates.append(p.accrual_end)
        pays.append(p.payment_date)
        amounts.append(amount * scale)
        times.append(t)
    return CashflowView(
        bond_id=bond.bond_id,
        settlement=settlement,
        compounding=bond.compounding,
        dates=tuple(dates),
        payment_dates=tuple(pays),
        amounts=tuple(amounts),
        times=tuple(times),
        accrued=accrued_abs * scale,
        outstanding=cur.notional,
        ex_coupon=ex,
        current_period=cur,
    )
