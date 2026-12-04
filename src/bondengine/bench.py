"""Benchmarks. Every figure is the median of repeated timed runs on seeded data,
reported together with the environment it ran on."""

from __future__ import annotations

import os
import platform
import statistics
import time
from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np

from . import __version__
from .cashflows import cashflow_view, settlement_date
from .datagen import generate_ticks, random_universe
from .engine import PricingEngine
from .marketdata import QuoteKind, Tick
from .pricing import dirty_from_yield_arrays, solve_yield_arrays
from .vectorized import compile_book, dirty_batch, yield_batch


def _median_time(fn: Callable[[], object], repeat: int = 5) -> float:
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def environment() -> dict[str, str]:
    return {
        "engine_version": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "system": f"{platform.system()} {platform.release()}",
        "cpu_count": str(os.cpu_count()),
        "threads": "1 (single-threaded engine; NumPy elementwise ops)",
    }


def _to_ticks(rows: list[dict[str, str]]) -> list[Tick]:
    out = []
    for r in rows:
        try:
            out.append(
                Tick(
                    int(r["seq"]),
                    r["bond_id"],
                    QuoteKind(r["kind"]),
                    float(r["bid"] or "nan"),
                    float(r["ask"] or "nan"),
                )
            )
        except ValueError:
            continue
    return out


def run_benchmarks(trade_date: date, n_bonds: int = 20_000, n_ticks: int = 200_000, seed: int = 42) -> dict[str, Any]:
    res: dict[str, Any] = {
        "environment": environment(),
        "params": {"n_bonds": n_bonds, "n_ticks": n_ticks, "seed": seed, "trade_date": trade_date.isoformat()},
    }

    t0 = time.perf_counter()
    bonds = random_universe(n_bonds, trade_date, seed)
    res["universe_build_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    book = compile_book(bonds, trade_date)
    res["compile_s"] = time.perf_counter() - t0
    res["max_flows_per_bond"] = int(book.n_flows.max())
    res["total_live_cashflows"] = book.total_flows

    rows = np.arange(len(book))
    rng = np.random.default_rng(seed)
    y = rng.uniform(0.01, 0.12, size=len(book))

    # vectorized pricing
    t_vec = _median_time(lambda: dirty_batch(book, rows, y))
    # scalar pricing on a subsample (pure Python loop), scaled to per-bond
    sub = min(2000, len(book))
    arrays = []
    for b in bonds[:sub]:
        v = cashflow_view(b, settlement_date(b, trade_date))
        a, e = v.float_arrays()
        arrays.append((a, e, v.compounding))
    t_sca = _median_time(
        lambda: [dirty_from_yield_arrays(a, e, m, yy) for (a, e, m), yy in zip(arrays, y[:sub], strict=True)], 3
    )
    res["pricing"] = {
        "vectorized_bonds_per_s": len(book) / t_vec,
        "vectorized_batch_ms": t_vec * 1e3,
        "scalar_bonds_per_s": sub / t_sca,
        "speedup_x": (len(book) / t_vec) / (sub / t_sca),
    }

    # yield solving
    target = dirty_batch(book, rows, y)
    t_yv = _median_time(lambda: yield_batch(book, rows, target))
    ys, iters, conv = yield_batch(book, rows, target)
    t_ys = _median_time(
        lambda: [solve_yield_arrays(a, e, m, tt) for (a, e, m), tt in zip(arrays, target[:sub], strict=True)], 3
    )
    res["yield_solve"] = {
        "vectorized_solves_per_s": len(book) / t_yv,
        "scalar_solves_per_s": sub / t_ys,
        "speedup_x": (len(book) / t_yv) / (sub / t_ys),
        "converged_pct": float(conv.mean() * 100),
        "iterations_mean": float(iters.mean()),
        "iterations_max": int(iters.max()),
        "max_abs_yield_error": float(np.nanmax(np.abs(ys - y))),
    }

    # streaming tick replay at several micro-batch sizes
    tick_rows = generate_ticks(bonds, trade_date, n_ticks, seed=seed + 1)
    ticks = _to_ticks(tick_rows)
    stream = {}
    for bs in (1, 64, 512, 4096):
        eng = PricingEngine(bonds, trade_date, book=book)  # compile cost reported separately
        n = len(ticks) if bs > 1 else min(len(ticks), 20_000)
        t0 = time.perf_counter()
        eng.run(iter(ticks[:n]), batch_size=bs)
        dt = time.perf_counter() - t0
        stream[str(bs)] = {
            "ticks": n,
            "ticks_per_s": n / dt,
            "batch_latency_us": eng.stats.latency_percentiles_us(),
            "per_tick_us_amortized": dt / n * 1e6,
            "conflated": eng.conflated,
            "validation": eng.validator.stats.as_dict(),
        }
    res["streaming"] = stream
    return res
