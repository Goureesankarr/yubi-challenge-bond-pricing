"""Report writers: machine-readable JSON + CSV and a self-contained HTML
dashboard (no external assets; light and dark themes; hover tooltips)."""

from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path
from typing import Any

from .engine import RISK_FIELDS


def write_prices_csv(path: Path, snapshot: list[dict[str, Any]]) -> str:
    cols = ["bond_id", "settlement", "last_seq", *RISK_FIELDS]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for row in snapshot:
            w.writerow(
                ["" if row[c] is None else (f"{row[c]:.12f}" if isinstance(row[c], float) else row[c]) for c in cols]
            )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))


# --------------------------------------------------------------------- HTML

_CSS = """
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--text-primary:#191919;
--text-secondary:#666666;--grid:#e6e6e6;--series-1:#257de0;--good:#008a17;--critical:#d03b3c;
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--surface-0);
color:var(--text-primary);margin:0;padding:24px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-0:#111111;--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#2c2c2c;
--series-1:#338ced;--good:#0aac23;--critical:#eb6263}}
.wrap{max-width:1180px;margin:0 auto}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 12px}
.sub{color:var(--text-secondary);margin-bottom:20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}
.tile,.card{background:var(--surface-1);border-radius:10px;padding:14px 16px}
.tile .k{color:var(--text-secondary);font-size:12px}.tile .v{font-size:24px;font-weight:600;margin-top:2px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px}
@media (max-width:860px){.grid2{grid-template-columns:1fr}}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}
th{color:var(--text-secondary);font-weight:500}td:first-child,th:first-child{text-align:left}
.ok{color:var(--good);font-weight:600}.bad{color:var(--critical);font-weight:600}
.scroll{max-height:420px;overflow:auto}
svg text{fill:var(--text-secondary);font-size:11px}
.axis{stroke:var(--grid)}.line{stroke:var(--series-1);stroke-width:2;fill:none}
.bar{fill:var(--series-1)}.tan{stroke:var(--text-secondary);stroke-width:1;stroke-dasharray:4 3;fill:none}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
border:1px solid var(--grid);border-radius:6px;padding:4px 8px;font-size:12px;display:none;
box-shadow:0 2px 8px rgba(0,0,0,.15)}
.hit{fill:transparent}
"""

_JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.style.display='block';tip.textContent=el.dataset.tip;
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px'});
 el.addEventListener('mouseleave',()=>{tip.style.display='none'});});
"""


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return html.escape(str(v))


def _bar_chart(items: list[tuple[str, float]], unit: str, w: int = 380, h: int = 0) -> str:
    if not items:
        return "<p class='sub'>No data.</p>"
    h = h or 30 * len(items) + 20
    pad_l, pad_b, pad_t = 110, 10, 10
    vmax = max(v for _, v in items) or 1.0
    bh = (h - pad_t - pad_b) / len(items)
    out = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img'>"]
    for i, (label, v) in enumerate(items):
        y = pad_t + i * bh
        bw = max(2.0, (w - pad_l - 64) * v / vmax)
        tipv = f"{label}: {v:,.2f} {unit}"
        out.append(f"<text x='{pad_l - 8}' y='{y + bh / 2 + 4:.1f}' text-anchor='end'>{html.escape(label)}</text>")
        out.append(f"<rect class='bar' x='{pad_l}' y='{y + 3:.1f}' width='{bw:.1f}' height='{bh - 6:.1f}' rx='4'/>")
        out.append(f"<text x='{pad_l + bw + 6:.1f}' y='{y + bh / 2 + 4:.1f}'>{v:,.0f}</text>")
        out.append(
            f"<rect class='hit' x='0' y='{y:.1f}' width='{w}' height='{bh:.1f}' data-tip='{html.escape(tipv)}'/>"
        )
    out.append("</svg>")
    return "".join(out)


def _price_yield_chart(curve: dict[str, Any], w: int = 520, h: int = 260) -> str:
    ys, ps = curve["yields"], curve["prices"]
    y0, p0, dpdy = curve["y0"], curve["p0"], curve["slope"]
    pl, pr, pt, pb = 50, 15, 12, 30
    xmin, xmax = min(ys), max(ys)
    pmin, pmax = min(ps), max(ps)
    pad = (pmax - pmin) * 0.08

    def sx(x: float) -> float:
        return pl + (x - xmin) / (xmax - xmin) * (w - pl - pr)

    def sy(p: float) -> float:
        return pt + (pmax + pad - p) / (pmax - pmin + 2 * pad) * (h - pt - pb)

    pts = " ".join(f"{sx(x):.1f},{sy(p):.1f}" for x, p in zip(ys, ps, strict=True))
    tan = f"{sx(xmin):.1f},{sy(p0 + dpdy * (xmin - y0)):.1f} {sx(xmax):.1f},{sy(p0 + dpdy * (xmax - y0)):.1f}"
    out = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='price-yield curve'>"]
    for k in range(5):
        pv = pmin + (pmax - pmin) * k / 4
        out.append(f"<line class='axis' x1='{pl}' x2='{w - pr}' y1='{sy(pv):.1f}' y2='{sy(pv):.1f}'/>")
        out.append(f"<text x='{pl - 6}' y='{sy(pv) + 4:.1f}' text-anchor='end'>{pv:.1f}</text>")
    for k in range(5):
        xv = xmin + (xmax - xmin) * k / 4
        out.append(f"<text x='{sx(xv):.1f}' y='{h - 10}' text-anchor='middle'>{xv * 100:.1f}%</text>")
    out.append(f"<polyline class='tan' points='{tan}'/>")
    out.append(f"<polyline class='line' points='{pts}'/>")
    out.append(
        f"<circle cx='{sx(y0):.1f}' cy='{sy(p0):.1f}' r='4' fill='var(--series-1)' "
        f"stroke='var(--surface-1)' stroke-width='2'/>"
    )
    step = (w - pl - pr) / max(1, len(ys) - 1)
    for x, p in zip(ys, ps, strict=True):
        out.append(
            f"<rect class='hit' x='{sx(x) - step / 2:.1f}' y='{pt}' width='{step:.1f}' height='{h - pt - pb}' "
            f"data-tip='yield {x * 100:.2f}% → clean {p:.4f}'/>"
        )
    out.append("</svg>")
    return "".join(out)


def _zero_curve_chart(curve: dict[str, Any], w: int = 520, h: int = 240) -> str:
    nodes = curve["nodes"]
    ts = [n["t"] for n in nodes]
    rs = [n["zero_rate"] * 100 for n in nodes]
    pl, pr, pt, pb = 46, 15, 12, 30
    rmin, rmax = min(rs), max(rs)
    span = (rmax - rmin) or 1.0
    rmin, rmax = rmin - 0.1 * span, rmax + 0.1 * span
    tmax = max(ts) * 1.05

    def sx(t: float) -> float:
        return pl + t / tmax * (w - pl - pr)

    def sy(r: float) -> float:
        return pt + (rmax - r) / (rmax - rmin) * (h - pt - pb)

    out = [f"<svg viewBox='0 0 {w} {h}' width='100%' role='img' aria-label='bootstrapped zero curve'>"]
    for k in range(5):
        rv = rmin + (rmax - rmin) * k / 4
        out.append(f"<line class='axis' x1='{pl}' x2='{w - pr}' y1='{sy(rv):.1f}' y2='{sy(rv):.1f}'/>")
        out.append(f"<text x='{pl - 6}' y='{sy(rv) + 4:.1f}' text-anchor='end'>{rv:.2f}%</text>")
    for k in range(5):
        tv = tmax * k / 4
        out.append(f"<text x='{sx(tv):.1f}' y='{h - 10}' text-anchor='middle'>{tv:.0f}y</text>")
    pts = " ".join(f"{sx(t):.1f},{sy(r):.1f}" for t, r in zip(ts, rs, strict=True))
    out.append(f"<polyline class='line' points='{pts}'/>")
    for t, r in zip(ts, rs, strict=True):
        out.append(
            f"<circle cx='{sx(t):.1f}' cy='{sy(r):.1f}' r='4' fill='var(--series-1)' "
            f"stroke='var(--surface-1)' stroke-width='2'/>"
        )
        out.append(
            f"<circle class='hit' cx='{sx(t):.1f}' cy='{sy(r):.1f}' r='12' "
            f"data-tip='{t:.2f}y → {r:.3f}% (cont. comp.)'/>"
        )
    out.append("</svg>")
    return "".join(out)


def write_html(path: Path, payload: dict[str, Any], snapshot: list[dict[str, Any]]) -> None:
    run = payload["run"]
    val = payload["validation"]
    stream = payload["streaming"]
    audit = payload["audit"]
    lat = stream.get("batch_latency_us", {})
    tiles = [
        ("Bonds loaded", f"{run['n_bonds']:,}"),
        ("Bonds priced", f"{run['n_priced']:,}"),
        ("Ticks processed", f"{stream['ticks']:,}"),
        ("Ticks rejected", f"{sum(val['rejected'].values()):,}"),
        ("Throughput", f"{stream['ticks_per_s']:,.0f}/s"),
        ("Batch p99 latency", f"{lat.get('p99', 0):,.0f} µs"),
        ("Invariants passed", f"{sum(c['passed'] for c in audit)}/{len(audit)}"),
    ]
    tile_html = "".join(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in tiles)

    audit_rows = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td class='{'ok' if c['passed'] else 'bad'}'>"
        f"{'✓ PASS' if c['passed'] else '✗ FAIL'}</td><td>{c['worst']:.2e}</td><td>{html.escape(c['detail'])}</td></tr>"
        for c in audit
    )
    rej = sorted(val["rejected"].items(), key=lambda kv: -kv[1])
    bench = payload.get("benchmarks")
    bench_html = ""
    if bench:
        lat_items = [(f"batch {k}", v["ticks_per_s"]) for k, v in bench["streaming"].items()]
        env = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>" for k, v in bench["environment"].items()
        )
        rows_b = "".join(
            f"<tr><td>{k}</td><td>{v['ticks']:,}</td><td>{v['ticks_per_s']:,.0f}</td>"
            f"<td>{v['batch_latency_us'].get('p50', 0):,.0f}</td><td>{v['batch_latency_us'].get('p99', 0):,.0f}</td>"
            f"<td>{v['per_tick_us_amortized']:.2f}</td></tr>"
            for k, v in bench["streaming"].items()
        )
        pr, ys = bench["pricing"], bench["yield_solve"]
        bench_html = f"""
<div class='grid2'>
 <div class='card'><h2>Stress benchmark: {bench["params"]["n_bonds"]:,} bonds</h2>
  <table><tr><th>Metric</th><th>Value</th></tr>
  <tr><td>Compile book</td><td>{bench["compile_s"]:.2f} s</td></tr>
  <tr><td>Vectorized pricing</td><td>{pr["vectorized_bonds_per_s"]:,.0f} bonds/s</td></tr>
  <tr><td>Scalar pricing</td><td>{pr["scalar_bonds_per_s"]:,.0f} bonds/s</td></tr>
  <tr><td>Pricing speed-up</td><td>{pr["speedup_x"]:.1f}×</td></tr>
  <tr><td>Vectorized yield solves</td><td>{ys["vectorized_solves_per_s"]:,.0f} /s</td></tr>
  <tr><td>Yield-solve speed-up</td><td>{ys["speedup_x"]:.1f}×</td></tr>
  <tr><td>Newton iterations (mean / max)</td><td>{ys["iterations_mean"]:.2f} / {ys["iterations_max"]}</td></tr>
  <tr><td>Max |yield error|</td><td>{ys["max_abs_yield_error"]:.1e}</td></tr>
  </table></div>
 <div class='card'><h2>Tick throughput by micro-batch size (ticks/s)</h2>{_bar_chart(lat_items, "ticks/s")}
  <table><tr><th>Batch</th><th>Ticks</th><th>Ticks/s</th><th>p50 µs</th><th>p99 µs</th><th>µs/tick</th></tr>{rows_b}</table>
 </div>
</div>
<div class='card' style='margin-bottom:12px'><h2>Environment</h2><table>{env}</table></div>"""

    auction = payload.get("auction")
    auction_html = ""
    if auction:
        a, ll = auction["result"], auction["loglog"]
        auction_html = f"""
<div class='card'><h2>Price elasticity of demand: {html.escape(auction["bond_id"])} new issue</h2>
<table><tr><th>Metric</th><th>Value</th></tr>
<tr><td>Issue size / total demand</td><td>{a["issue_size"]:,.0f} / {a["total_demand"]:,.0f}</td></tr>
<tr><td>Bid-to-cover</td><td>{a["bid_to_cover"]:.2f}×</td></tr>
<tr><td>Clearing yield</td><td>{a["clearing_yield"] * 100:.4f}%</td></tr>
<tr><td>Clearing clean price</td><td>{a["clearing_price"]:.4f}</td></tr>
<tr><td>Pro-rata fill at margin</td><td>{a["pro_rata_at_margin"] * 100:.1f}%</td></tr>
<tr><td>Demand semi-elasticity d lnQ/dy</td><td>{a["yield_semi_elasticity"]:.2f}</td></tr>
<tr><td>Price elasticity ε<sub>P</sub> (auction)</td><td>{a["price_elasticity"]:.3f}</td></tr>
<tr><td>ε<sub>P</sub> (log-log OLS on secondary trades)</td><td>{ll["elasticity"]:.3f} [{ll["ci_low"]:.3f}, {ll["ci_high"]:.3f}] 95% CI</td></tr>
</table></div>"""

    body_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{_fmt(r[c], 6 if c == 'yield' else 4)}</td>"
            for c in (
                "bond_id",
                "settlement",
                "clean_price",
                "accrued",
                "yield",
                "modified_duration",
                "convexity",
                "dv01",
            )
        )
        + "</tr>"
        for r in snapshot[:300]
    )
    curve = payload.get("price_yield_curve")
    curve_html = ""
    if curve:
        curve_html = (
            f"<div class='card'><h2>Price-yield curve: {html.escape(curve['bond_id'])}</h2>"
            f"<p class='sub'>Solid: exact price. Dashed: duration tangent at the live yield. "
            f"The gap between them is convexity.</p>{_price_yield_chart(curve)}</div>"
        )
    zc = payload.get("curve")
    zc_html = ""
    if zc and "nodes" in zc:
        krd_rows = "".join(
            f"<tr><td>{n['t']:.2f}y</td><td>{n['zero_rate'] * 100:.4f}%</td><td>{k:.4f}</td></tr>"
            for n, k in zip(zc["nodes"], zc["key_rate_durations"], strict=True)
        )
        zc_html = f"""<div class='grid2'>
 <div class='card'><h2>Bootstrapped zero curve ({len(zc["nodes"])} instruments, each repriced exactly)</h2>
 {_zero_curve_chart(zc)}</div>
 <div class='card'><h2>Key-rate durations: {html.escape(zc["krd_bond"])}</h2>
 <p class='sub'>Σ KRD = {zc["sum_krd"]:.6f} · effective duration = {zc["effective_duration"]:.6f}
 (they should agree: the interpolation scheme makes a parallel bump an exact parallel shift)</p>
 <table><tr><th>Node</th><th>Zero rate</th><th>KRD</th></tr>{krd_rows}</table></div></div>"""
    doc = f"""<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>Bond Pricing Engine: Run Report</title>
<style>{_CSS}</style></head><body class='viz-root'><div class='wrap'>
<h1>Bond Pricing Engine: Run Report</h1>
<div class='sub'>Trade date {run["trade_date"]} · universe {html.escape(run["universe"])} · ticks {html.escape(run["ticks"])}
 · output sha256 <code>{run["prices_sha256"][:16]}…</code></div>
<div class='tiles'>{tile_html}</div>
<div class='grid2'>
 <div class='card'><h2>Runtime invariant audit</h2><table><tr><th>Invariant</th><th>Result</th><th>Worst</th><th>Scope</th></tr>{audit_rows}</table></div>
 <div class='card'><h2>Rejected ticks by reason</h2>{_bar_chart(rej, "ticks")}</div>
</div>
<div class='grid2'>{curve_html}{auction_html}</div>
{zc_html}
{bench_html}
<div class='card'><h2>Priced universe (first 300 of {len(snapshot):,}; full set in prices.csv)</h2><div class='scroll'>
<table><tr><th>Bond</th><th>Settle</th><th>Clean</th><th>Accrued</th><th>Yield</th><th>Mod dur</th><th>Convexity</th><th>DV01</th></tr>
{body_rows}</table></div></div>
</div><div id='tip'></div><script>{_JS}</script></body></html>"""
    path.write_text(doc)
