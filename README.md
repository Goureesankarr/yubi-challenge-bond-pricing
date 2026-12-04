# Bond Pricing Engine: Yubi Engineering Campus Challenge, Problem 1

A deterministic, high-precision, high-throughput bond pricing engine. It takes term sheets and a live
market-data feed and produces clean/dirty prices, yields, accrued interest, duration, convexity, DV01,
a bootstrapped zero curve with key-rate durations, and price elasticity of demand. Every run audits
its own output against seven mathematical invariants.

## One-command run

```bash
make run
```

This builds the container (pinned base image, frozen `uv.lock`) and runs the full pipeline on
`data/sample/`. It writes `out/report.html` (dashboard), `out/report.json` and `out/prices.csv`.
The whole thing takes well under 3 minutes: the engine itself runs in about 20 s, including a
20,000-bond stress benchmark.

| Command | What it does |
|---|---|
| `make run` | Docker build + full pipeline on the sample data |
| `make test` | Full test suite inside the container (115 tests) |
| `make local` / `make local-test` | Same without Docker (needs [uv](https://docs.astral.sh/uv/)) |
| `make lint` | ruff + ruff format + mypy |
| `make bench` | Large stress benchmark (100k bonds, 1M ticks) |

Use your own data:

```bash
docker run --rm -v "$PWD/mydata:/data" -v "$PWD/out:/app/out" yubi-bondengine:1.0.0 \
  run --universe /data/bonds.csv --ticks /data/ticks.csv --trade-date 2026-12-04 --out /app/out
```

Price a single bond (prints the full cash-flow schedule and risk as JSON):

```bash
uv run bondengine price GSEC-7.18-2033 --yield 0.0712
uv run bondengine price UST-4.25-2034 --clean 98.75
```

## Architecture and execution flow

```
 bonds.csv ──► io.load_bonds ──► instruments.Bond (validated, exact Fractions)
                                        │
                                        ▼
                      schedule.build_periods      calendars (rule-based holidays,
                      (backward generation,  ◄──  business-day rolls)
                       stubs, EOM, amortization)  daycount (7 conventions, exact)
                                        │
                                        ▼
                      cashflows.cashflow_view(bond, settlement)
                      remaining flows, discount times, accrued, ex-coupon
                                        │
                ┌───────────────────────┼─────────────────────────┐
                ▼                       ▼                         ▼
        pricing.py (scalar)     vectorized.py (CSR batch)   reference.py (50-digit oracle)
        safeguarded Newton      lock-step Newton, NumPy     exact rationals + Decimal
                └──────────┬────────────┘                         │
                           ▼                                      │ parity checked
 ticks.csv ──► marketdata.TickValidator ──► engine.PricingEngine ◄┘ (tests + runtime audit)
              (seq, bands, crossed,         micro-batching, conflation,
               NaN, unknown id)             adaptive scalar/vector dispatch,
                                            fat-finger guard with confirmation
                                                   │
                                   ┌───────────────┼──────────────────┐
                                   ▼               ▼                  ▼
                              audit.py       curve.py           elasticity.py
                           (7 invariants)   bootstrap, KRD,     auction clearing,
                                            z-spread            log-log + bootstrap CI
                                   └───────────────┼──────────────────┘
                                                   ▼
                              report.py ──► prices.csv · report.json · report.html
```

| Module | Responsibility |
|---|---|
| `daycount.py` | ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (with stub decomposition), 30/360, 30E/360, 30E/360 ISDA, all returning exact `Fraction`s |
| `calendars.py` | TARGET, US_GOVT, INDIA (+ user holiday file), WEEKENDS, NULL; Following / Modified Following / Preceding / Modified Preceding |
| `schedule.py` | Coupon schedule generation, short/long front stubs, end-of-month rule, sinking-fund amortization |
| `cashflows.py` | Settlement-date view: remaining flows, discount times (ICMA street convention), accrued, ex-coupon |
| `pricing.py` | Price ↔ yield (safeguarded Newton), Macaulay/modified duration, convexity, DV01, yield elasticity |
| `vectorized.py` | Flat CSR cash-flow book + vectorized pricing, risk and yield solving |
| `reference.py` | 50-significant-digit oracle used to prove float64 precision |
| `marketdata.py` | Tick parsing and validation rules |
| `engine.py` | Streaming engine: validation → conflation → solve → jump guard → commit → risk |
| `curve.py` | Zero curve (log-linear DF), bootstrapping, z-spread, key-rate and effective duration |
| `elasticity.py` | Price elasticity of demand: uniform-price auction clearing and log-log regression |
| `audit.py` | Runtime invariant checks on the evaluation data |
| `bench.py` | Seeded benchmarks with environment capture |

## Input formats

**`bonds.csv`**. Required: `bond_id, issue_date, maturity_date, frequency (0/1/2/4/12), day_count`.
Optional: `coupon_rate` (decimal) or `coupon_pct`, `calendar`, `payment_convention`, `redemption`
(% of face), `first_coupon_date`, `eom`, `settlement_days`, `ex_coupon_days`,
`amortization` (`YYYY-MM-DD:fraction;...`), `yield_frequency`. Invalid rows are reported with a reason,
never silently dropped.

**`ticks.csv`**: `seq, bond_id, kind (PRICE|YIELD), bid, ask`. PRICE quotes are clean prices per 100.
YIELD quotes are annual decimals in the bond's compounding. One-sided quotes are allowed.

**`holidays.csv`**: `calendar, date`, for extra holidays such as Indian lunar-calendar holidays.

## Tests

```bash
make test        # in Docker
make local-test  # locally, with a coverage report (~93%)
```

- **Oracle parity**: day counts, TARGET calendar (every day 2000–2060), clean prices and accrued
  are checked against QuantLib on randomly generated bonds (Hypothesis, derandomized).
- **Precision**: float64 engine vs the 50-digit exact reference.
- **Invariants**: price ↔ yield round trip, strict monotonicity, convexity, analytic vs numerical
  risk, Σ key-rate durations = effective duration, bootstrap reprices every instrument.
- **Engine**: replay determinism, idempotent replays, batch-size invariance, conflation, every
  rejection rule, fat-finger confirmation, a bad first print not anchoring the guard.
- **Statistics**: the auction estimator recovers a planted elasticity, and the log-log bootstrap
  CI achieves nominal coverage.
- **End to end**: the CLI run is bit-for-bit reproducible (identical SHA-256 of `prices.csv`).

See `SUBMISSION.md` for the technical write-up.
