**Submission Header:** Problem 1: High-Precision Bond Pricing Engine
**Candidate Name:** `<FULL NAME>`
**Institution & Roll Identifier:** `<COLLEGE NAME> | <ROLL NUMBER>`
**GitHub Repository Link:** `<REPO URL>`
**Target Commit Hash:** `<COMMIT SHA>`

### 1. Problem Definition
Turn term sheets and a noisy quote feed into correct, reproducible prices, yields, accrued interest, risk
and demand elasticity for thousands of bonds at live speed, despite messy conventions and untrusted input.

### 2. Solution Approach with use case
A desk loads 1,000 bonds (G-Secs, NCDs, USTs, Bunds, zeros, sinking funds) and streams quotes:
1. Term sheets are validated; invalid rows are reported with a reason.
2. Each bond is compiled once into exact cash flows for its settlement date.
3. Each tick is validated, conflated, solved (price ↔ yield) and risk-measured.
4. The run audits 7 invariants on its own output and writes CSV, JSON and HTML.

**Trade-off:** exact rationals where it is cheap (once per bond per day) and float64 where it is hot (every tick). A 50-digit oracle proves the error is about 1e-14.

### 3. User Interface
`make run` produces an HTML dashboard (KPIs, invariant audit, rejections, price–yield and zero curves, KRDs, elasticity, benchmarks). `bondengine price` returns JSON.

### 4. System Architecture & Technical Approach
- **Model:** P(y)=Σaₖ(1+y/m)^(−m·tₖ), tₖ in the bond's day count (ICMA street convention).
- **Conventions:** 7 day counts returning exact `Fraction`s (ICMA stub decomposition); rule-based TARGET, US and India calendars; 4 roll rules; backward schedules with EOM, stubs, ex-coupon and amortization.
- **Solver:** safeguarded Newton (bracket plus bisection fallback). P is strictly decreasing, so convergence is guaranteed; mean 5.1 iterations.
- **Batch:** cash flows in flat CSR arrays, summed with `np.add.reduceat`. This replaced a padded N×K matrix that wasted 8× the work.
- **Streaming:** micro-batching, conflation, and adaptive dispatch (scalar for ≤8 bonds, vectorized above). Single writer; ordering by `seq`, never the clock.
- **Curve:** log-linear discount factors; bootstrap, z-spread, KRDs.
- **Elasticity:** a uniform-price auction gives s = d ln Q/dy, which bond maths converts to price elasticity ε_P = −s/D_mod. Log-log OLS with HC1 standard errors and a bootstrap CI covers secondary trades.

### 5. Invariants, Concurrency & Edge Conditions
115 tests (Hypothesis, 93% coverage); key invariants are re-checked at run time:
- QuantLib (used only as an oracle) parity ≤1e-9 for clean price, accrued and day counts (observed about 1e-13); TARGET calendar identical on every day 2000–2060.
- Float64 matches the 50-digit reference; round trip under 1e-12; price strictly decreasing and convex; analytic risk matches finite differences; ΣKRD = effective duration.
- Deterministic (byte-identical SHA-256), idempotent replays, invariant to batch size and path; each seq is processed at most once.
- Edge cases: leap years, Feb-EOM, ex-coupon windows, 1 day to maturity, yields from −2% to 150%, premium redemption; unattainable prices return NaN, never clamped.
- Adversarial feeds: crossed, NaN, unknown id, replayed seq, out-of-band, malformed, fat-fingers (500bp guard with 3-tick confirmation, so a bad first print cannot anchor).

### 6. Empirical Benchmarks
Apple M2, Python 3.12.14, NumPy 2.5.5, single thread; seeded synthetic universe (Nelson–Siegel curves, ~3% faults); medians of repeated runs.

| 20,000 bonds, 323k live cash flows | Result |
|---|---|
| Vectorized pricing | **8.7M bonds/s** (13× scalar) |
| Vectorized yield solves | **830k/s** (15× scalar), max error 5e-15 |
| Single-tick latency | **p50 34 µs**, p99 110 µs |
| Throughput (batch 4096) | **434k ticks/s** |
| `make run` (cold Docker build) | 2 min 11 s; engine 18 s |

### 7. Trade-Off Analysis & Scalability Limits
- `Fraction` compilation (~330 µs/bond) buys provable precision.
- CSR: 16 bytes per cash flow for SIMD throughput.
- Batch size trades latency against throughput: 34 µs at batch 1, 9 ms at batch 4096.
- **At 10× scale** compile becomes the bottleneck (about 70 s). Remedy: shard bonds across processes (no shared state, so determinism holds per shard), cache schedules across days, and port schedule generation to Rust. Pricing stays memory-bound and scales linearly.

### 8. AI Assistance Audit Log
Tools: Claude Code (Claude Opus 5.5) for implementation and tests; every change verified against QuantLib and the invariants.
1. **Solver tolerance:** the AI stopped Newton at a 1e-9 price error. Near maturity (dP/dy ≈ 3) that left a 3e-10 yield error, which the runtime audit caught. Fix: a 1e-13 tolerance plus a final Newton step, giving 5e-15.
2. **Replay bug:** JUMP-rejected ticks did not advance `seq`, so replaying a feed resubmitted them until the confirmation rule accepted a fat-finger. The idempotence test caught it. Fix: `TickValidator.consume`.
3. **Layout and convention:** padding to 161 flows wasted most of the work, and CSR gave a 6× speed-up. A property test also exposed a case where QuantLib returns 0 accrued when a bond is ex-coupon at accrual start. I documented our full-period rebate as a deliberate deviation.
