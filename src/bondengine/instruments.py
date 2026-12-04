"""Term-sheet model.

A :class:`Bond` is an immutable, validated description of a fixed-income
instrument. All monetary and rate fields are stored as exact ``Fraction``
values, parsed from their decimal string form, so ``"7.18"`` percent is
exactly 718/10000 and not the nearest binary float.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from typing import Any

from .calendars import BusinessDayConvention, Calendar, get_calendar
from .daycount import DayCount
from .errors import TermSheetError

VALID_FREQUENCIES = (0, 1, 2, 4, 12)


def to_fraction(value: Any) -> Fraction:
    """Exact conversion; floats go via ``repr`` so 0.1 means 1/10, not the
    binary approximation 3602879701896397/36028797018963968."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        return Fraction(repr(value))
    return Fraction(str(value).strip())


def to_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError as exc:
        raise TermSheetError(f"invalid ISO date: {value!r}") from exc


@dataclass(frozen=True)
class Bond:
    """Fixed-rate (or zero-coupon) bullet / amortizing bond.

    Prices are quoted per 100 of *outstanding* face at settlement.
    ``coupon_rate`` is an annual decimal (0.0718 = 7.18%).
    ``amortization`` holds ``(date, fraction_of_original_face)`` principal
    repayments, which must fall on scheduled coupon dates.
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Fraction
    frequency: int
    day_count: DayCount
    calendar: Calendar = field(default_factory=lambda: get_calendar("WEEKENDS"))
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    redemption: Fraction = Fraction(100)
    first_coupon_date: date | None = None
    eom: bool = True
    settlement_days: int = 1
    ex_coupon_days: int = 0
    amortization: tuple[tuple[date, Fraction], ...] = ()
    yield_frequency: int | None = None

    def __post_init__(self) -> None:
        errs: list[str] = []
        if not self.bond_id:
            errs.append("bond_id is required")
        if self.maturity_date <= self.issue_date:
            errs.append("maturity_date must be after issue_date")
        if self.frequency not in VALID_FREQUENCIES:
            errs.append(f"frequency must be one of {VALID_FREQUENCIES}")
        if not (Fraction(0) <= self.coupon_rate < Fraction(1)):
            errs.append("coupon_rate must be in [0, 1) (annual decimal)")
        if self.frequency == 0 and self.coupon_rate != 0:
            errs.append("zero-coupon bonds (frequency=0) must have coupon_rate=0")
        if self.redemption <= 0:
            errs.append("redemption must be positive")
        if self.settlement_days < 0 or self.ex_coupon_days < 0:
            errs.append("settlement_days and ex_coupon_days must be >= 0")
        if self.first_coupon_date is not None and not (self.issue_date < self.first_coupon_date <= self.maturity_date):
            errs.append("first_coupon_date must lie in (issue_date, maturity_date]")
        if self.yield_frequency is not None and self.yield_frequency not in (1, 2, 4, 12):
            errs.append("yield_frequency must be 1, 2, 4 or 12")
        total_amort = sum((a for _, a in self.amortization), Fraction(0))
        if any(a <= 0 for _, a in self.amortization):
            errs.append("amortization amounts must be positive")
        if total_amort >= 1:
            errs.append("amortization must repay strictly less than 100% before maturity")
        if any(not (self.issue_date < d < self.maturity_date) for d, _ in self.amortization):
            errs.append("amortization dates must lie strictly between issue and maturity")
        if len({d for d, _ in self.amortization}) != len(self.amortization):
            errs.append("duplicate amortization dates")
        if errs:
            raise TermSheetError(f"{self.bond_id or '<unnamed>'}: " + "; ".join(errs))

    @property
    def compounding(self) -> int:
        """Compounding frequency used for yield quotes."""
        if self.yield_frequency is not None:
            return self.yield_frequency
        return self.frequency if self.frequency else 1

    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency if self.frequency else 0

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any], holidays: Mapping[str, list[date]] | None = None) -> Bond:
        """Build from a CSV/JSON row (string values are fine)."""

        def opt(key: str) -> Any:
            v = row.get(key)
            return None if v is None or str(v).strip() == "" else v

        try:
            cal_name = str(opt("calendar") or "WEEKENDS").upper()
            extra = (holidays or {}).get(cal_name, [])
            amort_raw = opt("amortization")
            amort: tuple[tuple[date, Fraction], ...] = ()
            if amort_raw:
                if isinstance(amort_raw, str):
                    pairs = [p.split(":") for p in amort_raw.split(";") if p.strip()]
                else:
                    pairs = list(amort_raw)
                amort = tuple(sorted((to_date(d), to_fraction(a)) for d, a in pairs))
            coupon = to_fraction(opt("coupon_rate") or 0)
            if opt("coupon_pct") is not None:
                coupon = to_fraction(opt("coupon_pct")) / 100
            return cls(
                bond_id=str(row["bond_id"]).strip(),
                issue_date=to_date(row["issue_date"]),
                maturity_date=to_date(row["maturity_date"]),
                coupon_rate=coupon,
                frequency=int(opt("frequency") or 0),
                day_count=DayCount.parse(str(opt("day_count") or "ACT/ACT ICMA")),
                calendar=get_calendar(cal_name, extra),
                payment_convention=BusinessDayConvention.parse(str(opt("payment_convention") or "FOLLOWING")),
                redemption=to_fraction(opt("redemption") or 100),
                first_coupon_date=to_date(opt("first_coupon_date")) if opt("first_coupon_date") else None,
                eom=str(opt("eom") or "true").strip().lower() in ("1", "true", "yes", "y"),
                settlement_days=int(opt("settlement_days") or 1),
                ex_coupon_days=int(opt("ex_coupon_days") or 0),
                amortization=amort,
                yield_frequency=int(opt("yield_frequency")) if opt("yield_frequency") else None,
            )
        except KeyError as exc:
            raise TermSheetError(f"missing required field {exc.args[0]!r}") from exc
        except (ValueError, ZeroDivisionError) as exc:
            if isinstance(exc, TermSheetError):
                raise
            raise TermSheetError(f"{row.get('bond_id', '<unnamed>')}: {exc}") from exc
