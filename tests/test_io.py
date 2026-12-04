from pathlib import Path

from bondengine.io import load_bonds, load_holidays
from bondengine.marketdata import Reject, Tick, read_ticks

HEADER = "bond_id,issue_date,maturity_date,coupon_rate,frequency,day_count\n"


def test_load_bonds_collects_errors_and_duplicates(tmp_path: Path):
    f = tmp_path / "b.csv"
    f.write_text(
        HEADER + "A,2024-01-01,2030-01-01,0.05,2,30/360\nA,2024-01-01,2031-01-01,0.05,2,30/360\n"
        "B,2024-01-01,2020-01-01,0.05,2,30/360\nC,not-a-date,2030-01-01,0.05,2,30/360\n"
        "D,2024-01-01,2030-01-01,0.05,2,BUS/252\n"
    )
    bonds, errors = load_bonds(f)
    assert [b.bond_id for b in bonds] == ["A"]
    assert {e["bond_id"] for e in errors} == {"A", "B", "C", "D"}


def test_load_bonds_json(tmp_path: Path):
    f = tmp_path / "b.json"
    f.write_text(
        '[{"bond_id": "J", "issue_date": "2024-01-01", "maturity_date": "2030-01-01", '
        '"coupon_rate": 0.05, "frequency": 2, "day_count": "ACT/ACT ICMA"}]'
    )
    bonds, errors = load_bonds(f)
    assert len(bonds) == 1 and not errors


def test_read_ticks_flags_malformed_rows(tmp_path: Path):
    f = tmp_path / "t.csv"
    f.write_text("seq,bond_id,kind,bid,ask\n1,A,PRICE,99.5,99.7\nx,A,PRICE,1,2\n2,A,SWAP,1,2\n3,A,YIELD,,0.05\n")
    out = list(read_ticks(f))
    assert isinstance(out[0], Tick) and out[0].mid == 99.6
    assert out[1][0] is Reject.MALFORMED and out[2][0] is Reject.MALFORMED
    assert out[3].one_sided and out[3].mid == 0.05


def test_load_holidays(tmp_path: Path):
    f = tmp_path / "h.csv"
    f.write_text("calendar,date\nindia,2026-11-09\n")
    assert str(load_holidays(f)["INDIA"][0]) == "2026-11-09"
    assert load_holidays(None) == {}
