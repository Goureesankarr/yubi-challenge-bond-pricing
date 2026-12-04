"""Rebuild data/sample/{bonds,ticks}.csv deterministically.

bonds.csv = 14 hand-written term sheets (data/sample/handcrafted.csv, including one
deliberately invalid row) + 986 seeded synthetic bonds. ticks.csv = 60,000 seeded
ticks with ~3% injected faults.

    uv run python scripts/make_sample_data.py
"""

import csv
from datetime import date
from pathlib import Path

from bondengine.datagen import BOND_FIELDS, bond_to_row, generate_ticks, random_universe, write_ticks
from bondengine.io import load_bonds

TRADE_DATE = date(2026, 12, 4)
ROOT = Path(__file__).resolve().parent.parent / "data" / "sample"


def main() -> None:
    hand, errors = load_bonds(ROOT / "handcrafted.csv")
    print(f"handcrafted: {len(hand)} valid, {len(errors)} invalid (expected: BAD-MATURITY)")
    synthetic = random_universe(986, TRADE_DATE, seed=2026)
    with (ROOT / "handcrafted.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    with (ROOT / "bonds.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=BOND_FIELDS)
        w.writeheader()
        w.writerows(rows)
        for b in synthetic:
            w.writerow(bond_to_row(b))
    write_ticks(ROOT / "ticks.csv", generate_ticks(hand + synthetic, TRADE_DATE, 60_000, seed=2027))
    print("wrote", ROOT / "bonds.csv", "and", ROOT / "ticks.csv")


if __name__ == "__main__":
    main()
