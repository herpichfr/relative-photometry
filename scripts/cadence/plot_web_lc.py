#!/usr/bin/env python
"""plot_web_lc.py -- the web light-curve view (src/relphot/web/static/app.js plotNightLc) in matplotlib, two panels
per target: left = the validation ("ref", production-equivalent) run, right = the synthetic 90 s ("c90") run.

For every row of targets.csv (identified by RA/Dec and Gaia id, never by object id -- ids differ between databases) and
for every c90 detection without a production counterpart (same star, |dtc| < T14/2; at most --max-new per night, by
SNR) a PNG (300 dpi) is written to --out (default /ssdsto1/data/tmp/test_cadence/figures) plus index.html.

What is drawn, as in the web view: points with flux_err bars, relative flux (flux / median), x = BJD_TDB - 2460000, the
web's running median (box of 10 points, centred, shrinking at the edges: solid where the box is full, dashed on the shrunk
edges; app.js runningMedian), the trapezoid fit of each transit event of the night (from relphot.transit_shape of the
panel's database: baseline * (1 - depth * shape), tc +- 1.5 T14; grey dashed when superseded), a dotted line at tc for an
event with no full shape (lower limit / incomplete), the search box when the night has no event for the star in the
database. Extras: a time-matched running median (window --tmatch-min minutes, default 21, the same in both panels) and the
literature transit window (green) of the two planets. Both panels share the time and flux axes.

The light curves come from the run's lc/<stem>_lightcurves.parquet (best aperture, kept epochs, the table the database is
loaded from) so every star can be drawn, also those the database does not store; the events come from the databases
(--left-dsn / --right-dsn: 'auto' = the scratch databases relphot_cadence_ref / _c90, 'prod' = the production database,
READ-ONLY, 'none' = no database, search boxes only).
"""
from __future__ import annotations

import argparse
import csv
import html
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cadence_common as cc  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BJD0 = 2460000.0
LC_MEDIAN_BOX = 10


# ------------------------------------------------------------------ the web's numerics (app.js)
def running_median(x, y, box):
    """app.js runningMedian: [(x, median, n_points)] of consecutive-point windows, symmetric and shrinking at the ends."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 2:
        return np.empty(0), np.empty(0), np.empty(0, int)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    h0 = 0.5 if box % 2 == 0 else 0.0
    xs, ys, ns = [], [], []
    c = h0
    while c <= n - 1 - h0 + 1e-9:
        size = int(min(box, 2 * c + 1, 2 * (n - 1 - c) + 1) + 1e-9)
        half = (size - 1) / 2.0
        lo = int(round(c - half))
        hi = int(round(c + half)) + 1
        ys.append(float(np.median(y[lo:hi])))
        xs.append(x[int(c)] if float(c).is_integer() else 0.5 * (x[int(c - 0.5)] + x[int(c + 0.5)]))
        ns.append(size)
        c += 1.0
    return np.array(xs), np.array(ys), np.array(ns)


def time_median(x, y, minutes, min_points=2):
    """Median of the points within +- minutes/2 of each point (a time-matched floating median)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    half = minutes / 2.0 / 1440.0
    lo = np.searchsorted(x, x - half, side="left")
    hi = np.searchsorted(x, x + half, side="right")
    med = np.array([np.median(y[a:b]) if b - a >= min_points else np.nan for a, b in zip(lo, hi)])
    return x, med


def trapezoid_shape(t, tc, t14_d, ingress_frac):
    tau = max(ingress_frac * t14_d, 1e-3 * t14_d)
    return np.clip((t14_d / 2.0 - np.abs(t - tc)) / tau, 0.0, 1.0)


def mad_sigma(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


# ------------------------------------------------------------------ one run (files + database)
class Run:
    def __init__(self, label, rdir: Path, stem: str, night: str, dsn: str | None):
        self.label, self.dir, self.stem, self.night = label, Path(rdir), stem, night
        lc = self.dir / "lc"
        self.stars = pd.read_parquet(lc / f"{stem}_starstats.parquet")
        self.sm = pd.read_parquet(lc / f"{stem}_search_metrics.parquet")
        self.lcs = pd.read_parquet(lc / f"{stem}_lightcurves.parquet", columns=["star_id", "bjd_tdb", "lc", "lc_err"])
        self.conn = None
        self.night_id = None
        if dsn:
            try:
                self.conn = cc.ro_connect(dsn)
                with self.conn.cursor() as cur:
                    cur.execute("SELECT night_id FROM relphot.night WHERE label = %s AND telescope = 'ROBO43'", (night,))
                    row = cur.fetchone()
                self.night_id = row[0] if row else None
                if self.night_id is None:
                    print(f"WARNING: {label}: night {night} not in the database; search boxes only")
            except Exception as exc:  # database unreachable: draw without the fits
                print(f"WARNING: {label}: no database overlay ({exc})")
                self.conn = None

    def star_at(self, ra, dec, max_arcsec=2.0):
        d_ra = (self.stars["ra"].to_numpy() - ra) * math.cos(math.radians(dec)) * 3600.0
        d_dec = (self.stars["dec"].to_numpy() - dec) * 3600.0
        sep = np.hypot(d_ra, d_dec)
        i = int(np.argmin(sep))
        return int(self.stars["star_id"].iloc[i]) if sep[i] <= max_arcsec else None

    def curve(self, star_id):
        d = self.lcs[self.lcs["star_id"] == star_id].sort_values("bjd_tdb")
        y = d["lc"].to_numpy(float)
        med = np.nanmedian(y) if y.size else np.nan
        return d["bjd_tdb"].to_numpy(float), y / med, d["lc_err"].to_numpy(float) / med

    def search_row(self, star_id):
        r = self.sm[self.sm["star_id"] == star_id]
        return None if r.empty else r.iloc[0]

    def events(self, ra, dec):
        """Transit events of the night for the object nearest (ra, dec) in the database ([] when none)."""
        if self.conn is None or self.night_id is None:
            return []
        box = 4.0 / 3600.0
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT obj_id, ra, dec FROM relphot.object WHERE ra BETWEEN %s AND %s AND dec BETWEEN %s AND %s",
                (ra - box / max(math.cos(math.radians(dec)), 0.1), ra + box / max(math.cos(math.radians(dec)), 0.1),
                 dec - box, dec + box),
            )
            cand = cur.fetchall()
            if not cand:
                return []
            sep = [math.hypot((r[1] - ra) * math.cos(math.radians(dec)), r[2] - dec) * 3600.0 for r in cand]
            j = int(np.argmin(sep))
            if sep[j] > 2.5:
                return []
            obj_id = cand[j][0]
            cur.execute(
                "SELECT d.det_id, d.tc_bjd_tdb, d.duration_h, d.depth, d.snr, d.status, d.auto_status, d.auto_reason, "
                "d.superseded_by, s.tc, s.depth, s.t14_h, s.ingress_frac, s.converged, s.t14_lower_limit, "
                "s.incomplete_reason FROM relphot.detection d LEFT JOIN relphot.transit_shape s USING (det_id) "
                "WHERE d.obj_id = %s AND d.night_id = %s AND d.kind = 'transit' ORDER BY d.det_id",
                (obj_id, self.night_id),
            )
            cols = ["det_id", "det_tc", "det_dur_h", "det_depth", "snr", "status", "auto_status", "auto_reason",
                    "superseded_by", "tc", "depth", "t14_h", "ingress_frac", "converged", "t14_lower_limit",
                    "incomplete_reason"]
            ev = [dict(zip(cols, r)) for r in cur.fetchall()]
        for e in ev:
            e["obj_id"] = obj_id
        return ev


# ------------------------------------------------------------------ drawing
def draw_panel(ax, run: Run, star_id, ra, dec, box, tmatch_min, lit):
    t, y, e = run.curve(star_id)
    ok = np.isfinite(t) & np.isfinite(y)
    x = t - BJD0
    ax.errorbar(x[ok], y[ok], yerr=np.where(np.isfinite(e[ok]), e[ok], 0.0), fmt="o", ms=2.5, color="0.35",
                ecolor="0.75", elinewidth=0.5, capsize=0, zorder=2)
    mx, my, mn = running_median(x, y, box)
    if mx.size:
        full = np.flatnonzero(mn == box)
        if full.size:
            a, b = full[0], full[-1]
            ax.plot(mx[a:b + 1], my[a:b + 1], "-", color="k", lw=1.8, zorder=4, label=f"running median ({box} points)")
            if a > 0:
                ax.plot(mx[:a + 1], my[:a + 1], "--", color="k", lw=1.8, zorder=4)
            if b < len(mx) - 1:
                ax.plot(mx[b:], my[b:], "--", color="k", lw=1.8, zorder=4)
        else:
            ax.plot(mx, my, "--", color="k", lw=1.8, zorder=4, label=f"running median ({box} points, shrunk)")
    tx, tm = time_median(x, y, tmatch_min)
    ax.plot(tx, tm, "-", color="tab:blue", lw=1.2, alpha=0.9, zorder=3, label=f"median over {tmatch_min:g} min")
    drawn = []
    events = run.events(ra, dec)
    for ev in events:
        sup = ev["superseded_by"] is not None
        txt = f"det {ev['det_id']}: {ev['status']}" + (f" / auto {ev['auto_status']}" if ev["auto_status"] else "")
        full_shape = ev["depth"] is not None and ev["t14_h"] is not None and ev["ingress_frac"] is not None
        if full_shape:
            t14 = ev["t14_h"] / 24.0
            tt = ev["tc"] + (np.linspace(0, 1, 241) - 0.5) * 3.0 * t14
            ax.plot(tt - BJD0, 1.0 - ev["depth"] * trapezoid_shape(tt, ev["tc"], t14, ev["ingress_frac"]),
                    "--" if sup else "-", color="0.55" if sup else "tab:red", lw=1.5, zorder=5,
                    label=("superseded " if sup else "") + f"trapezoid fit ({'converged' if ev['converged'] else 'not converged'})")
            drawn.append(f"{txt}; fit depth {100 * ev['depth']:.2f} % T14 {ev['t14_h']:.2f} h")
        elif ev["tc"] is not None or ev["det_tc"] is not None:
            tc = ev["tc"] if ev["tc"] is not None else ev["det_tc"]
            ax.axvline(tc - BJD0, ls=":", color="0.55" if sup else "tab:red", lw=1.4, zorder=5)
            drawn.append(f"{txt}; no full shape ({ev['incomplete_reason'] or 'lower limit'})")
    if not events:
        r = run.search_row(star_id)
        if r is not None and bool(r.get("transit_candidate", False)) and np.isfinite(r["transit_tc_bjd_tdb"]):
            tc, half = r["transit_tc_bjd_tdb"] - BJD0, r["transit_duration_hours"] / 48.0
            ax.axvspan(tc - half, tc + half, color="tab:red", alpha=0.08, zorder=1)
            ax.axvline(tc - half, ls="--", color="tab:red", lw=0.8)
            ax.axvline(tc + half, ls="--", color="tab:red", lw=0.8)
            ax.plot([tc - half, tc + half], [1 - r["transit_depth"]] * 2, ls="--", color="tab:red", lw=1.0)
            drawn.append(f"search box only: SNR {r['transit_snr']:.1f}, depth {100 * r['transit_depth']:.2f} %, "
                         f"{r['transit_duration_hours']:.2f} h, tier {int(r['transit_tier'])}")
    if lit:
        ax.axvspan(lit[0] - BJD0, lit[1] - BJD0, color="tab:green", alpha=0.13, zorder=0, label="literature window")
    cad = float(np.median(np.diff(np.sort(t[ok])))) * 86400.0 if ok.sum() > 2 else float("nan")
    ax.set_title(f"{run.label}: {int(ok.sum())} points, cadence {cad:.0f} s, rms {100 * mad_sigma(y[ok]):.2f} %",
                 fontsize=9)
    return x[ok], y[ok], e[ok], events, drawn


def make_figure(left: Run, right: Run, row: dict, out_png: Path, args) -> dict | None:
    ra, dec = float(row["ra"]), float(row["dec"])
    sl, sr = left.star_at(ra, dec), right.star_at(ra, dec)
    if sl is None or sr is None:
        print(f"SKIP {row['name']}: no star within 2\" in the {'left' if sl is None else 'right'} run")
        return None
    lit = None
    if row.get("lit_tc"):
        tc, t14 = float(row["lit_tc"]), float(row["lit_t14_h"]) / 24.0
        lit = (tc - t14 / 2.0, tc + t14 / 2.0)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharex=True, sharey=True)
    res = [draw_panel(axes[0], left, sl, ra, dec, args.box, args.tmatch_min, lit),
           draw_panel(axes[1], right, sr, ra, dec, args.box, args.tmatch_min, lit)]
    allx = np.concatenate([r[0] for r in res])
    ally = np.concatenate([r[1] for r in res])
    ymin, ymax = np.nanpercentile(ally, [0.5, 99.5])
    for ev_list in (res[0][3], res[1][3]):
        for ev in ev_list:
            if ev["depth"] is not None:
                ymin = min(ymin, 1.0 - ev["depth"])
    pad = 0.15 * (ymax - ymin)
    axes[0].set_ylim(ymin - pad, ymax + pad)
    axes[0].set_xlim(float(allx.min()) - 0.003, float(allx.max()) + 0.003)
    for ax in axes:
        ax.set_xlabel("BJD_TDB - 2460000 (d)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("relative flux")
    h, lab = axes[1].get_legend_handles_labels()
    axes[1].legend(h, lab, fontsize=7, loc="lower left")
    gaia = row.get("gaia_id") or "no Gaia id"
    fig.suptitle(f"{row['night']}  [{row['role']}]  {row['name']}  Gaia {gaia}  (star {sl}/{sr}; production obj "
                 f"{row.get('prod_obj_id') or '-'}, det {row.get('prod_det_id') or '-'})", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    return {"png": out_png.name, "night": row["night"], "role": row["role"], "name": row["name"], "gaia": gaia,
            "note": row.get("note", ""), "left": res[0][4], "right": res[1][4]}


def new_detections(left: Run, right: Run, exclude: set, max_new: int):
    """Candidate events of the right run with no counterpart in the left one (same star, |dtc| < T14/2)."""
    out = []
    sm = right.sm[right.sm["transit_candidate"].astype(bool)].sort_values("transit_snr", ascending=False)
    for _, r in sm.iterrows():
        sid = int(r["star_id"])
        if sid in exclude:
            continue
        sl = left.star_at(float(r["ra"]), float(r["dec"]))
        lr = left.search_row(sl) if sl is not None else None
        half = float(r["transit_duration_hours"]) / 48.0
        has = (lr is not None and bool(lr.get("transit_candidate", False))
               and abs(float(lr["transit_tc_bjd_tdb"]) - float(r["transit_tc_bjd_tdb"])) < half)
        if not has:
            out.append(r)
        if len(out) >= max_new:
            break
    return out


def write_index(path: Path, items: list[dict], args) -> None:
    rows = []
    for night in sorted({i["night"] for i in items}):
        rows.append(f"<h2>{night}</h2>")
        for it in [i for i in items if i["night"] == night]:
            ev = "".join(f"<li>{html.escape(args.left_label)}: {html.escape(s)}</li>" for s in it["left"])
            ev += "".join(f"<li>{html.escape(args.right_label)}: {html.escape(s)}</li>" for s in it["right"])
            rows.append(
                f"<figure><a href='{it['png']}'><img src='{it['png']}' loading='lazy'></a><figcaption>"
                f"<b>{html.escape(it['name'])}</b> &middot; {html.escape(it['role'])} &middot; Gaia {html.escape(str(it['gaia']))}"
                f"<br>{html.escape(it['note'] or '')}<ul>{ev}</ul></figcaption></figure>")
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>cadence test light curves</title>"
        "<style>:root{color-scheme:light dark}body{font:14px system-ui;max-width:1400px;margin:1em auto;padding:0 16px}"
        "img{width:100%}figure{margin:1.5em 0}figcaption{font-size:13px}</style>"
        f"<h1>T80S-like cadence test: {html.escape(args.left_label)} (left) vs {html.escape(args.right_label)} (right)</h1>"
        "<p>Web light-curve view reimplemented in matplotlib (see plot_web_lc.py). Black: running median of 10 points "
        f"(dashed on the shrunk edges); blue: median over {args.tmatch_min:g} min; red: trapezoid fit / search box; "
        "green: literature transit window.</p>" + "\n".join(rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(cc.ROOT))
    ap.add_argument("--targets", default=str(Path(__file__).resolve().parent / "targets.csv"))
    ap.add_argument("--out", default=None, help="default <root>/figures")
    ap.add_argument("--left-dir", default="{root}/{night}/ref/relphot")
    ap.add_argument("--right-dir", default="{root}/{night}/c90/relphot")
    ap.add_argument("--left-suffix", default="", help="light-curve stem = production stem + suffix")
    ap.add_argument("--right-suffix", default="_c90")
    ap.add_argument("--left-label", default="production-equivalent (ref)")
    ap.add_argument("--right-label", default="synthetic 90 s (c90)")
    ap.add_argument("--left-dsn", default="auto", help="'auto' (relphot_cadence_ref), 'prod' (READ-ONLY), 'none' or a DSN")
    ap.add_argument("--right-dsn", default="auto", help="'auto' (relphot_cadence_c90), 'prod' (READ-ONLY), 'none' or a DSN")
    ap.add_argument("--only", default="", help="comma-separated substrings of target name/role to draw")
    ap.add_argument("--no-new", action="store_true", help="skip the new c90 detections")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--box", type=int, default=LC_MEDIAN_BOX)
    ap.add_argument("--tmatch-min", type=float, default=21.0)
    args = ap.parse_args()

    root = Path(args.root)
    out = cc.assert_safe_out(args.out or root / "figures")
    out.mkdir(parents=True, exist_ok=True)

    def resolve(spec, which):
        if spec == "none":
            return None
        if spec == "prod":
            return cc.prod_dsn()
        if spec == "auto":
            try:
                return cc.scratch_dsn(which)
            except Exception:
                return None
        return spec

    ldsn, rdsn = resolve(args.left_dsn, "ref"), resolve(args.right_dsn, "c90")
    with open(args.targets, newline="") as fh:
        targets = list(csv.DictReader(fh))
    only = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    if only:
        targets = [t for t in targets if any(s in (t["name"] + " " + t["role"]).lower() for s in only)]
    items = []
    for night in cc.NIGHTS:
        rows = [t for t in targets if t["night"] == night]
        if not rows and args.no_new:
            continue
        stem = cc.STEMS[night]
        try:
            left = Run(args.left_label, Path(args.left_dir.format(root=root, night=night)), stem + args.left_suffix, night, ldsn)
            right = Run(args.right_label, Path(args.right_dir.format(root=root, night=night)), stem + args.right_suffix, night, rdsn)
        except (OSError, ValueError) as exc:
            print(f"ERROR: night {night}: {exc}")
            return 1
        used = set()
        for row in rows:
            slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{row['night']}_{row['role']}_{row['name']}").strip("_")
            it = make_figure(left, right, row, out / f"{slug}.png", args)
            if it:
                items.append(it)
                used.add(right.star_at(float(row["ra"]), float(row["dec"])))
        if not args.no_new:
            for r in new_detections(left, right, used, args.max_new):
                row = {"night": night, "role": "new_c90_detection", "name": f"star {int(r['star_id'])}",
                       "gaia_id": str(r.get("gaia_id") or ""), "ra": r["ra"], "dec": r["dec"], "prod_obj_id": "",
                       "prod_det_id": "", "lit_tc": "", "lit_t14_h": "",
                       "note": f"c90 candidate SNR {r['transit_snr']:.1f}, depth {100 * r['transit_depth']:.2f} %, "
                               f"{r['transit_duration_hours']:.2f} h, tier {int(r['transit_tier'])}, flags {r['transit_flags_str']}: "
                               "no counterpart in the validation run"}
                it = make_figure(left, right, row, out / f"new_{night}_star{int(r['star_id'])}.png", args)
                if it:
                    items.append(it)
    write_index(out / "index.html", items, args)
    print(f"wrote {len(items)} figures and {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
