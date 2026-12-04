"""Market-data ingestion and validation.

Quotes arrive as a stream of ticks. Each tick passes a chain of independent
validation rules before it can touch engine state. A rejected tick is
recorded with its reason and never applied. Invariants enforced here:

* **Monotonic sequencing**: per bond, a tick whose ``seq`` is <= the last
  processed ``seq`` (duplicate or out-of-order replay) is rejected, so state
  never regresses and replaying a feed is idempotent. Every seq is processed
  at most once, including ticks rejected by the later (yield-space) checks.
* **Sanity bands**: non-finite, non-positive or crossed (bid > ask) quotes,
  and yields outside the pricing domain, are rejected.
* **Fat-finger guard**: a mid that jumps more than ``max_jump_bp`` (in yield
  terms) from the last accepted mid is rejected as an outlier, unless
  ``confirm_ticks`` consecutive outliers agree (genuine regime shift).
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class QuoteKind(StrEnum):
    PRICE = "PRICE"  # clean price per 100
    YIELD = "YIELD"  # annual decimal yield, bond's compounding


@dataclass(frozen=True, slots=True)
class Tick:
    seq: int
    bond_id: str
    kind: QuoteKind
    bid: float
    ask: float

    @property
    def one_sided(self) -> bool:
        return math.isnan(self.bid) or math.isnan(self.ask)

    @property
    def mid(self) -> float:
        if math.isnan(self.bid):
            return self.ask
        if math.isnan(self.ask):
            return self.bid
        return 0.5 * (self.bid + self.ask)


class Reject(StrEnum):
    UNKNOWN_BOND = "UNKNOWN_BOND"
    NON_FINITE = "NON_FINITE"
    CROSSED = "CROSSED"
    OUT_OF_BAND = "OUT_OF_BAND"
    STALE_SEQ = "STALE_SEQ"
    JUMP = "JUMP"
    MALFORMED = "MALFORMED"


@dataclass
class ValidationConfig:
    min_price: float = 1.0
    max_price: float = 500.0
    min_yield: float = -0.05
    max_yield: float = 1.0
    max_jump_bp: float = 500.0
    confirm_ticks: int = 3


@dataclass
class ValidationStats:
    accepted: int = 0
    rejected: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, object]:
        return {"accepted": self.accepted, "rejected": dict(sorted(self.rejected.items()))}


def _parse_float(s: str) -> float:
    s = (s or "").strip()
    return float(s) if s else math.nan


def read_ticks(path: Path) -> Iterator[Tick | tuple[Reject, str]]:
    """Stream ticks from CSV (``seq,bond_id,kind,bid,ask``). Malformed rows are
    yielded as ``(Reject.MALFORMED, raw)`` so the caller can count them."""
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                yield Tick(
                    seq=int(row["seq"]),
                    bond_id=row["bond_id"].strip(),
                    kind=QuoteKind(row["kind"].strip().upper()),
                    bid=_parse_float(row["bid"]),
                    ask=_parse_float(row["ask"]),
                )
            except (KeyError, ValueError, AttributeError):
                yield Reject.MALFORMED, str(row)


class TickValidator:
    """Stateful validator. ``check`` is O(1) per tick (dict lookups only)."""

    def __init__(self, known_ids: Iterable[str], config: ValidationConfig | None = None) -> None:
        self.known = frozenset(known_ids)
        self.cfg = config or ValidationConfig()
        self.last_seq: dict[str, int] = {}
        self.last_mid_yield: dict[str, float] = {}
        self.stats = ValidationStats()

    def check(self, t: Tick) -> Reject | None:
        """Static checks (everything except the yield-space jump guard)."""
        if t.bond_id not in self.known:
            return Reject.UNKNOWN_BOND
        if t.one_sided and math.isnan(t.mid):
            return Reject.NON_FINITE
        for v in (t.bid, t.ask):
            if not math.isnan(v) and not math.isfinite(v):
                return Reject.NON_FINITE
        if not t.one_sided:
            # bid/ask in price space: bid <= ask; in yield space: bid yield >= ask yield
            if t.kind is QuoteKind.PRICE and t.bid > t.ask:
                return Reject.CROSSED
            if t.kind is QuoteKind.YIELD and t.bid < t.ask:
                return Reject.CROSSED
        lo, hi = (
            (self.cfg.min_price, self.cfg.max_price)
            if t.kind is QuoteKind.PRICE
            else (self.cfg.min_yield, self.cfg.max_yield)
        )
        for v in (t.bid, t.ask):
            if not math.isnan(v) and not (lo <= v <= hi):
                return Reject.OUT_OF_BAND
        if t.seq <= self.last_seq.get(t.bond_id, -1):
            return Reject.STALE_SEQ
        return None

    def commit(self, t: Tick, mid_yield: float) -> None:
        self.last_seq[t.bond_id] = t.seq
        self.last_mid_yield[t.bond_id] = mid_yield
        self.stats.accepted += 1

    def consume(self, t: Tick) -> None:
        """Mark a sequence number as processed without applying it (for ticks
        rejected after the static checks). Each seq is processed at most once,
        so a replayed feed can never re-submit a previously rejected tick."""
        self.last_seq[t.bond_id] = max(t.seq, self.last_seq.get(t.bond_id, -1))

    def reject(self, reason: Reject) -> None:
        self.stats.rejected[reason.value] += 1
