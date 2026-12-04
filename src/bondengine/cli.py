"""Command-line entry point.

bondengine run      price a universe from a tick feed, audit, report
bondengine price    price one bond from a yield or a clean price
bondengine bench    stress benchmarks on a seeded synthetic universe
bondengine generate write a seeded synthetic universe + tick feed
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .audit import run_audit
from .bench import run_benchmarks
from .cashflows import cashflow_view, settlement_date
from .curve import bootstrap, effective_duration, key_rate_durations
from .datagen import generate_bids, generate_ticks, random_universe, write_bonds, write_ticks
from .elasticity import clear_auction, estimate_loglog
from .engine import PricingEngine
from .errors import BondEngineError
from .io import load_bonds, load_holidays
from .marketdata import ValidationConfig, read_ticks
from .pricing import clean_price, risk, yield_from_clean
from .report import write_html, write_json, write_prices_csv


def _date(s: str) -> date:
    return date.fromisoformat(s)


def _log(msg: str) -> None:
    print(f"[bondengine] {msg}", flush=True)


def cmd_run(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    holidays = load_holidays(Path(args.holidays) if args.holidays else None)
    bonds, errors = load_bonds(Path(args.universe), holidays)
    _log(f"loaded {len(bonds)} bonds ({len(errors)} rejected term sheets)")
    for e in errors[:10]:
        _log(f"  term sheet rejected: {e['bond_id']}: {e['error']}")

    t0 = time.perf_counter()
    eng = PricingEngine(bonds, args.trade_date, ValidationConfig(max_jump_bp=args.max_jump_bp))
    compile_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    eng.run(read_ticks(Path(args.ticks)), batch_size=args.batch_size)
    stream_s = time.perf_counter() - t0
    n_ticks = sum(b.n_in for b in eng.stats.batches)
    _log(f"streamed {n_ticks:,} ticks in {stream_s:.2f}s ({n_ticks / max(stream_s, 1e-9):,.0f} ticks/s)")

    snap = eng.snapshot()
    sha = write_prices_csv(out / "prices.csv", snap)
    audit = [c.as_dict() for c in run_audit(eng)]
    for c in audit:
        _log(f"  invariant {'PASS' if c['passed'] else 'FAIL'}  {c['name']}  (worst {c['worst']:.2e})")

    payload: dict[str, object] = {
        "engine_version": __version__,
        "run": {
            "trade_date": args.trade_date.isoformat(),
            "universe": args.universe,
            "ticks": args.ticks,
            "n_bonds": len(bonds),
            "n_priced": int(np.isfinite(eng.state["yield"]).sum()),
            "term_sheet_errors": errors,
            "prices_sha256": sha,
            "compile_s": compile_s,
        },
        "validation": eng.validator.stats.as_dict(),
        "streaming": {
            "ticks": n_ticks,
            "seconds": stream_s,
            "ticks_per_s": n_ticks / max(stream_s, 1e-9),
            "batch_size": args.batch_size,
            "batches": len(eng.stats.batches),
            "conflated": eng.conflated,
            "batch_latency_us": eng.stats.latency_percentiles_us(),
        },
        "audit": audit,
    }

    # Price-yield curve, curve analytics and auction demo on the first priced bond.
    priced = [i for i in range(len(bonds)) if np.isfinite(eng.state["yield"][i])]
    if priced:
        i0 = priced[0]
        b0 = bonds[i0]
        v0 = cashflow_view(b0, eng.book.settlement[i0])
        y0 = float(eng.state["yield"][i0])
        grid = [max(-0.009, y0 - 0.04 + k * 0.002) for k in range(41)]
        rk = risk(v0, y0)
        payload["price_yield_curve"] = {
            "bond_id": b0.bond_id,
            "y0": y0,
            "p0": rk.clean_price,
            "slope": -rk.modified_duration * rk.dirty_price,
            "yields": grid,
            "prices": [clean_price(v0, g) for g in grid],
        }
        # Bootstrapped zero curve: one plain bullet bond nearest each standard tenor.
        settle0 = eng.book.settlement[i0]
        ref = bonds[i0]
        cands = [  # one market only: same calendar, day count and frequency as the reference bond
            i
            for i in priced
            if bonds[i].frequency == ref.frequency
            and bonds[i].day_count is ref.day_count
            and bonds[i].calendar.name == ref.calendar.name
            and not bonds[i].amortization
            and eng.book.settlement[i] == settle0
        ]
        chosen: list[int] = []
        for tenor in (0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30):
            best = min(cands, key=lambda i: abs((bonds[i].maturity_date - settle0).days / 365 - tenor), default=None)
            if (
                best is not None
                and best not in chosen
                and all(bonds[best].maturity_date != bonds[c].maturity_date for c in chosen)
            ):
                chosen.append(best)
        if len(chosen) >= 3:
            try:
                inst = [(bonds[i], float(eng.state["clean_price"][i])) for i in chosen]
                curve = bootstrap(args.trade_date, inst, settle0)
                vlast = cashflow_view(max(inst, key=lambda bp: bp[0].maturity_date)[0], settle0)
                krd = key_rate_durations(vlast, curve)
                payload["curve"] = {
                    "instruments": [bonds[i].bond_id for i in chosen],
                    "nodes": [{"t": t, "zero_rate": r} for t, r in zip(curve.times, curve.rates, strict=True)],
                    "krd_bond": vlast.bond_id,
                    "key_rate_durations": krd,
                    "sum_krd": sum(krd),
                    "effective_duration": effective_duration(vlast, curve),
                }
            except BondEngineError as exc:
                payload["curve"] = {"error": str(exc)}
        # new-issue auction on the first priced bond
        bids = generate_bids(400, y0, true_semi_elasticity=60.0, total_size=5_000.0, seed=11)
        res = clear_auction(bids, 3_000.0, v0)
        rng = np.random.default_rng(3)
        # synthetic secondary-market trades with true elasticity -1.8 (demo of the estimator)
        px = rk.clean_price * np.exp(rng.normal(0, 0.04, 250))
        qty = 1_000 * (px / rk.clean_price) ** -1.8 * np.exp(rng.normal(0, 0.10, 250))
        payload["auction"] = {
            "bond_id": b0.bond_id,
            "result": res.as_dict(),
            "loglog": estimate_loglog(px, qty).as_dict(),
        }

    if not args.no_bench:
        _log(f"running stress benchmark ({args.bench_bonds:,} bonds, {args.bench_ticks:,} ticks)...")
        b: dict[str, Any] = run_benchmarks(args.trade_date, args.bench_bonds, args.bench_ticks)
        payload["benchmarks"] = b
        _log(
            f"  vectorized pricing {b['pricing']['vectorized_bonds_per_s']:,.0f} bonds/s "
            f"({b['pricing']['speedup_x']:.0f}x scalar); yield solves "
            f"{b['yield_solve']['vectorized_solves_per_s']:,.0f}/s"
        )

    write_json(out / "report.json", payload)
    write_html(out / "report.html", payload, snap)
    ok = all(c["passed"] for c in audit)
    _log(f"wrote {out / 'prices.csv'}, {out / 'report.json'}, {out / 'report.html'}")
    _log(f"done in {time.perf_counter() - t_start:.1f}s; invariants {'ALL PASS' if ok else 'FAILED'}")
    return 0 if ok else 2


def cmd_price(args: argparse.Namespace) -> int:
    bonds, errors = load_bonds(Path(args.universe))
    if errors:
        _log(f"warning: {len(errors)} term sheets rejected")
    match = [b for b in bonds if b.bond_id == args.bond_id]
    if not match:
        _log(f"unknown bond {args.bond_id}")
        return 1
    b = match[0]
    settle = args.settlement or settlement_date(b, args.trade_date)
    v = cashflow_view(b, settle)
    y = args.yield_ if args.yield_ is not None else yield_from_clean(v, args.clean)
    out = {
        "bond_id": b.bond_id,
        "settlement": settle.isoformat(),
        "ex_coupon": v.ex_coupon,
        **risk(v, y).as_dict(),
        "cashflows": [
            {"date": d.isoformat(), "pay_date": p.isoformat(), "amount": float(a), "t": float(t)}
            for d, p, a, t in zip(v.dates, v.payment_dates, v.amounts, v.times, strict=True)
        ],
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    res = run_benchmarks(args.trade_date, args.bonds, args.ticks)
    print(json.dumps(res, indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bonds = random_universe(args.bonds, args.trade_date, args.seed)
    write_bonds(out / "bonds.csv", bonds)
    write_ticks(out / "ticks.csv", generate_ticks(bonds, args.trade_date, args.ticks, seed=args.seed + 1))
    _log(f"wrote {args.bonds} bonds and {args.ticks} ticks to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondengine", description="Deterministic high-precision bond pricing engine")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="price a universe from a tick feed and write reports")
    r.add_argument("--universe", default="data/sample/bonds.csv")
    r.add_argument("--ticks", default="data/sample/ticks.csv")
    r.add_argument("--holidays", default="data/sample/holidays.csv")
    r.add_argument("--trade-date", type=_date, default=date(2026, 12, 4))
    r.add_argument("--out", default="out")
    r.add_argument("--batch-size", type=int, default=512)
    r.add_argument("--max-jump-bp", type=float, default=500.0)
    r.add_argument("--no-bench", action="store_true")
    r.add_argument("--bench-bonds", type=int, default=20_000)
    r.add_argument("--bench-ticks", type=int, default=200_000)
    r.set_defaults(fn=cmd_run)

    pr = sub.add_parser("price", help="price a single bond")
    pr.add_argument("bond_id")
    pr.add_argument("--universe", default="data/sample/bonds.csv")
    pr.add_argument("--trade-date", type=_date, default=date(2026, 12, 4))
    pr.add_argument("--settlement", type=_date)
    g = pr.add_mutually_exclusive_group(required=True)
    g.add_argument("--yield", dest="yield_", type=float, help="annual decimal yield, e.g. 0.0712")
    g.add_argument("--clean", type=float, help="clean price per 100")
    pr.set_defaults(fn=cmd_price)

    b = sub.add_parser("bench", help="stress benchmarks")
    b.add_argument("--bonds", type=int, default=20_000)
    b.add_argument("--ticks", type=int, default=200_000)
    b.add_argument("--trade-date", type=_date, default=date(2026, 12, 4))
    b.set_defaults(fn=cmd_bench)

    gn = sub.add_parser("generate", help="write a synthetic universe + tick feed")
    gn.add_argument("--bonds", type=int, default=500)
    gn.add_argument("--ticks", type=int, default=50_000)
    gn.add_argument("--seed", type=int, default=2026)
    gn.add_argument("--trade-date", type=_date, default=date(2026, 12, 4))
    gn.add_argument("--out", default="data/generated")
    gn.set_defaults(fn=cmd_generate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args))
    except BondEngineError as exc:
        _log(f"error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
