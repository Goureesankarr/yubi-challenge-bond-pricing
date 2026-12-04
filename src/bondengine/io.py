"""File loaders. Bad rows are collected with a reason, never silently dropped."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

from .errors import BondEngineError
from .instruments import Bond, to_date


def load_holidays(path: Path | None) -> dict[str, list[date]]:
    """CSV ``calendar,date`` of extra holidays (e.g. lunar-calendar holidays)."""
    out: dict[str, list[date]] = defaultdict(list)
    if path is None or not path.exists():
        return out
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            out[row["calendar"].strip().upper()].append(to_date(row["date"]))
    return out


def load_bonds(path: Path, holidays: dict[str, list[date]] | None = None) -> tuple[list[Bond], list[dict[str, str]]]:
    """Load term sheets from CSV or JSON. Returns ``(bonds, errors)``."""
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text())
    else:
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
    bonds, errors, seen = [], [], set()
    for r in rows:
        try:
            b = Bond.from_mapping(r, holidays)
            if b.bond_id in seen:
                raise BondEngineError(f"duplicate bond_id {b.bond_id}")
            seen.add(b.bond_id)
            bonds.append(b)
        except BondEngineError as exc:
            errors.append({"bond_id": str(r.get("bond_id", "")), "error": str(exc)})
    return bonds, errors
