"""Seeded synthetic data: bond universes, tick feeds (with injected faults) and
auction bid books. Used for the sample data set, the stress benchmarks and
the out-of-sample property tests. Nothing in the engine is tuned to it."""

from __future__ import annotations

import csv
import math
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from .calendars import BusinessDayConvention, get_calendar
from .cashflows import cashflow_view, settlement_date
from .dates import add_months
from .daycount import DayCount
from .elasticity import Bid
from .instruments import Bond
from .pricing import clean_price

BOND_FIELDS = [
    "bond_id",
    "issue_date",
    "maturity_date",
    "coupon_rate",
    "frequency",
    "day_count",
    "calendar",
    "payment_convention",
    "redemption",
    "first_coupon_date",
    "eom",
    "settlement_days",
    "ex_coupon_days",
    "amortization",
    "yield_frequency",
]

# (day count, frequency, calendar, settlement days, ex-coupon days, weight): market archetypes
ARCHETYPES = [
    (DayCount.THIRTY_360, 2, "INDIA", 1, 0, 0.20),  # Indian G-Sec style
    (DayCount.ACT_365F, 1, "INDIA", 1, 0, 0.20),  # Indian corporate NCD style
    (DayCount.ACT_ACT_ICMA, 2, "US_GOVT", 1, 0, 0.20),  # UST style
    (DayCount.ACT_ACT_ICMA, 1, "TARGET", 2, 0, 0.15),  # Bund style
    (DayCount.ACT_ACT_ICMA, 2, "WEEKENDS", 1, 7, 0.05),  # Gilt style (ex-div)
    (DayCount.THIRTY_E_360, 1, "TARGET", 2, 0, 0.10),  # Eurobond
    (DayCount.ACT_360, 4, "WEEKENDS", 2, 0, 0.05),  # quarterly money-market style
    (DayCount.ACT_ACT_ISDA, 2, "WEEKENDS", 1, 0, 0.05),
]


def random_bond(rng: np.random.Generator, bond_id: str, trade_date: date) -> Bond:
    w = np.array([a[-1] for a in ARCHETYPES])
    dc, freq, cal, sd, exd, _ = ARCHETYPES[int(rng.choice(len(ARCHETYPES), p=w / w.sum()))]
    kind = rng.random()
    issue = trade_date - timedelta(days=int(rng.integers(30, 15 * 365)))
    tenor_m = int(rng.choice([12, 24, 36, 60, 84, 120, 180, 240, 360, 480]))
    maturity = add_months(issue, tenor_m) + timedelta(days=int(rng.integers(0, 40)))
    if maturity <= trade_date + timedelta(days=10):
        maturity = trade_date + timedelta(days=int(rng.integers(30, 3650)))
    coupon = Fraction(int(rng.integers(0, 1200)), 10000) if freq else Fraction(0)
    amort: tuple[tuple[date, Fraction], ...] = ()
    first = None
    if kind < 0.07:  # zero coupon
        freq, coupon = 0, Fraction(0)
    elif kind < 0.14:  # odd first coupon (long or short stub)
        first = add_months(issue, 12 // freq + int(rng.integers(-2, 4)))
        if not (issue < first < maturity):
            first = None
    elif kind < 0.20:  # sinking fund: two partial redemptions on coupon dates
        b0 = Bond(bond_id, issue, maturity, coupon, freq, dc, get_calendar(cal))
        from .schedule import unadjusted_dates

        ds = [d for d in unadjusted_dates(b0)[1:-1] if d > trade_date]
        if len(ds) >= 6:
            amort = ((ds[len(ds) // 3], Fraction(1, 4)), (ds[-2], Fraction(1, 4)))
    return Bond(
        bond_id=bond_id,
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        calendar=get_calendar(cal),
        payment_convention=BusinessDayConvention.FOLLOWING,
        first_coupon_date=first,
        settlement_days=sd,
        ex_coupon_days=exd if freq else 0,
        amortization=amort,
    )


def random_universe(n: int, trade_date: date, seed: int = 42) -> list[Bond]:
    rng = np.random.default_rng(seed)
    return [random_bond(rng, f"SYN{i:06d}", trade_date) for i in range(n)]


def bond_to_row(b: Bond) -> dict[str, str]:
    return {
        "bond_id": b.bond_id,
        "issue_date": b.issue_date.isoformat(),
        "maturity_date": b.maturity_date.isoformat(),
        "coupon_rate": str(float(b.coupon_rate)),
        "frequency": str(b.frequency),
        "day_count": b.day_count.value,
        "calendar": b.calendar.name,
        "payment_convention": b.payment_convention.value,
        "redemption": str(float(b.redemption)),
        "first_coupon_date": b.first_coupon_date.isoformat() if b.first_coupon_date else "",
        "eom": "true" if b.eom else "false",
        "settlement_days": str(b.settlement_days),
        "ex_coupon_days": str(b.ex_coupon_days),
        "amortization": ";".join(f"{d.isoformat()}:{float(a)}" for d, a in b.amortization),
        "yield_frequency": str(b.yield_frequency or ""),
    }


def write_bonds(path: Path, bonds: list[Bond]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BOND_FIELDS)
        w.writeheader()
        for b in bonds:
            w.writerow(bond_to_row(b))


# Nelson-Siegel parameters (beta0, beta1, beta2, tau) per market, keyed by calendar
MARKET_CURVES = {
    "INDIA": (0.0720, -0.0110, 0.0060, 2.0),
    "US_GOVT": (0.0450, -0.0050, -0.0040, 1.5),
    "TARGET": (0.0290, -0.0080, 0.0050, 2.5),
    "WEEKENDS": (0.0430, -0.0030, 0.0020, 2.0),
    "NULL": (0.0430, -0.0030, 0.0020, 2.0),
}


def nelson_siegel(t: float, b0: float, b1: float, b2: float, tau: float) -> float:
    x = max(t, 1e-6) / tau
    f = (1 - math.exp(-x)) / x
    return b0 + b1 * f + b2 * (f - math.exp(-x))


def fair_yields(bonds: list[Bond], trade_date: date, rng: np.random.Generator) -> np.ndarray:
    """A realistic cross-section: market curve(maturity) + credit spread for
    corporate-style conventions + small idiosyncratic noise."""
    out = np.empty(len(bonds))
    for i, b in enumerate(bonds):
        t = (b.maturity_date - trade_date).days / 365.0
        y = nelson_siegel(t, *MARKET_CURVES.get(b.calendar.name, MARKET_CURVES["WEEKENDS"]))
        if b.day_count in (DayCount.ACT_365F, DayCount.THIRTY_E_360) or b.amortization:
            y += float(rng.uniform(0.008, 0.025))  # corporate / Eurobond credit spread
        out[i] = y + float(rng.normal(0, 0.0005))
    return out


def generate_ticks(
    bonds: list[Bond], trade_date: date, n_ticks: int, seed: int = 7, fault_rate: float = 0.03
) -> list[dict[str, str]]:
    """Yields start at a realistic curve-implied level and random-walk in small
    steps; quotes alternate between clean price and yield form. ``fault_rate``
    of ticks are deliberately corrupted (crossed, NaN, unknown id, replayed seq,
    fat-finger jump, out-of-band)."""
    rng = np.random.default_rng(seed)
    n = len(bonds)
    base = fair_yields(bonds, trade_date, rng)
    views = [cashflow_view(b, settlement_date(b, trade_date)) for b in bonds]
    rows: list[dict[str, str]] = []
    for seq in range(n_ticks):
        i = int(rng.integers(0, n))
        base[i] = min(max(base[i] + rng.normal(0, 0.00005), 0.001), 0.25)
        half_spread = float(rng.uniform(0.0001, 0.0015))
        kind = "PRICE" if rng.random() < 0.6 else "YIELD"
        if kind == "PRICE":
            bid = clean_price(views[i], base[i] + half_spread)
            ask = clean_price(views[i], base[i] - half_spread)
        else:
            bid, ask = base[i] + half_spread, base[i] - half_spread
        bid_s, ask_s, bid_id, seq_out = f"{bid:.6f}", f"{ask:.6f}", bonds[i].bond_id, seq
        if rng.random() < fault_rate:
            fault = int(rng.integers(0, 6))
            if fault == 0:
                bid_s, ask_s = ask_s, bid_s  # crossed
            elif fault == 1:
                bid_s = "nan"
                ask_s = ""
            elif fault == 2:
                bid_id = "UNKNOWN" + str(int(rng.integers(0, 99)))
            elif fault == 3:
                seq_out = max(0, seq - int(rng.integers(1, 50)))  # replay
            elif fault == 4:
                mult = 1.6 if kind == "PRICE" else 3.0
                bid_s, ask_s = f"{bid * mult:.6f}", f"{ask * mult:.6f}"  # fat finger
            else:
                bid_s, ask_s = "-5", "-4"  # out of band
        rows.append({"seq": str(seq_out), "bond_id": bid_id, "kind": kind, "bid": bid_s, "ask": ask_s})
    return rows


def write_ticks(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["seq", "bond_id", "kind", "bid", "ask"])
        w.writeheader()
        w.writerows(rows)


def generate_bids(
    n: int, center_yield: float, true_semi_elasticity: float, total_size: float, seed: int = 11
) -> list[Bid]:
    """Bid book whose cumulative demand follows Q(y) = Q0 * exp(s * (y - y0)),
    i.e. a constant yield semi-elasticity ``s``. Lets tests check that the
    auction estimator recovers a known ground truth."""
    rng = np.random.default_rng(seed)
    ys = np.sort(rng.uniform(center_yield - 0.01, center_yield + 0.01, size=n))
    q0 = total_size / math.exp(true_semi_elasticity * (ys[-1] - center_yield))
    cum = q0 * np.exp(true_semi_elasticity * (ys - center_yield))  # cumulative demand at each bid
    qty = np.diff(np.concatenate([[0.0], cum]))
    return [Bid(f"INV{j:04d}", float(y), float(q)) for j, (y, q) in enumerate(zip(ys, qty, strict=True))]
