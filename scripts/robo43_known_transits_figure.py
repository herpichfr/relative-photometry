#!/usr/bin/env python
"""Publication figures of two ROBO43 known-planet transits.

For each target (WASP-4 b and WASP-145 A b by default) the top panel shows the
per-night median-ensemble light curve from relphot.lightcurve, relative to the
baseline, as blue points with their flux_err error bars. It also carries:

- the 10-point running ("floating") median, solid where the window has the
  full box and dashed at the shrunken ends (the dashed parts start and end at
  the solid part's end points);
- the fitted trapezoid from relphot.transit_shape, sampled from -1.5 T14 to
  +1.5 T14 about mid-transit, in red.

The bottom panel (O-C) shows the residuals rel_flux - model(t) at each epoch
with their flux errors, a zero line, and the residual mean and 16th/84th
percentiles as dashed lines.

Colours and sizes follow the relphot web per-night plot
(src/relphot/web/static/app.js: plotNightLc, runningMedianTraces,
trapezoidTrace, residualTraces, residualYAxis), converted at 0.75 pt per web
px. No legend, title or annotation is drawn; only the axis titles.

Writes, into the output directory, one single-column figure per target (PDF
and EPS, 4.5 x 3.4 in) and one combined figure with the two targets side by
side (PDF and EPS, 9.0 x 3.4 in).

This script is read-only: it only SELECTs from the results database and writes
figure files into the output directory.

The baseline (the upper median of the finite flux), the running median and the
trapezoid follow src/relphot/web/static/app.js (plotNightLc, runningMedian and
trapezoidShape).

Usage:
    python scripts/robo43_known_transits_figure.py [--outdir DIR]
        [--det obj_id:night_id:det_id:name ...]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from relphot.db import connect  # noqa: E402

DEFAULT_OUTDIR = Path(
    "/home/herpich/Dropbox/relative-photometry/docs/figures/robo43_known_transits"
)
DEFAULT_TARGETS = [
    "2484:4:54:WASP-4 b",
    "2762:5:71160:WASP-145 A b",
]
RUNNING_MEDIAN_BOX = 10
N_MODEL_SAMPLES = 241
T14_SPAN = 1.5
SINGLE_FIGSIZE = (4.5, 3.4)
COMBINED_FIGSIZE = (9.0, 3.4)
HEIGHT_RATIOS = [0.73, 0.23]
HSPACE = 0.08

LC_COLOR = "#1f77b4"
MEDIAN_COLOR = (20 / 255, 20 / 255, 20 / 255)
MODEL_COLOR = (200 / 255, 30 / 255, 30 / 255)
RES_POINT_COLOR = "#555555"
RES_ERR_COLOR = "#aaaaaa"  # Solid equivalent to #555555 at 0.5 alpha (EPS-safe)
RES_MEAN_COLOR = (20 / 255, 20 / 255, 20 / 255)
RES_PCT_COLOR = (130 / 255, 130 / 255, 130 / 255)
GRID_COLOR = "#eeeeee"
XLABEL = "Time from mid-transit (h)"
YLABEL = "Relative flux"
RES_YLABEL = "O−C (flux)"


@dataclass
class Target:
    obj_id: int
    night_id: int
    det_id: int
    name: str


@dataclass
class Curve:
    name: str
    stem: str
    n: int
    baseline: float
    depth: float
    t14_h: float
    ingress_frac: float
    x: np.ndarray
    rel: np.ndarray
    rel_err: np.ndarray
    xc: np.ndarray
    med: np.ndarray
    med_full: np.ndarray
    xg: np.ndarray
    mg: np.ndarray
    res: np.ndarray
    res_mean: float
    res_p16: float
    res_p84: float


def parse_target(text: str) -> Target:
    parts = text.split(":", 3)
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"expected obj_id:night_id:det_id:name, got {text!r}"
        )
    try:
        obj_id, night_id, det_id = (int(p) for p in parts[:3])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"non-integer id in {text!r}") from exc
    name = parts[3].strip()
    if not name:
        raise argparse.ArgumentTypeError(f"empty name in {text!r}")
    return Target(obj_id, night_id, det_id, name)


def to_float_array(values) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


def fetch_lightcurve(cur, target: Target) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cur.execute(
        "SELECT bjd_tdb, flux, flux_err FROM relphot.lightcurve "
        "WHERE obj_id=%s AND night_id=%s",
        (target.obj_id, target.night_id),
    )
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(
            f"{target.name}: no relphot.lightcurve row for "
            f"obj_id={target.obj_id} night_id={target.night_id}"
        )
    bjd_arr, flux_arr, err_arr = row
    if bjd_arr is None or flux_arr is None:
        raise RuntimeError(f"{target.name}: lightcurve bjd_tdb or flux is NULL")
    bjd = to_float_array(bjd_arr)
    flux = to_float_array(flux_arr)
    err = (
        np.full(flux.size, np.nan)
        if err_arr is None
        else to_float_array(err_arr)
    )
    if bjd.size != flux.size or err.size != flux.size:
        raise RuntimeError(
            f"{target.name}: bjd_tdb, flux and flux_err lengths differ"
        )
    return bjd, flux, err


def fetch_fit(cur, target: Target) -> tuple[float, float, float, float]:
    cur.execute(
        "SELECT tc, depth, t14_h, ingress_frac FROM relphot.transit_shape WHERE det_id=%s",
        (target.det_id,),
    )
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(
            f"{target.name}: no relphot.transit_shape row for det_id={target.det_id}"
        )
    names = ("tc", "depth", "t14_h", "ingress_frac")
    missing = [n for n, v in zip(names, row) if v is None]
    if missing:
        raise RuntimeError(
            f"{target.name}: transit_shape for det_id={target.det_id} has NULL "
            f"{', '.join(missing)}"
        )
    tc, depth, t14_h, ingress_frac = (float(v) for v in row)
    if t14_h <= 0:
        raise RuntimeError(f"{target.name}: t14_h must be positive, got {t14_h}")
    return tc, depth, t14_h, ingress_frac


def fetch_night_date(cur, night_id: int) -> str:
    cur.execute(
        "SELECT to_char(night_date,'YYYYMMDD') FROM relphot.night WHERE night_id=%s",
        (night_id,),
    )
    row = cur.fetchone()
    if row is None:
        raise RuntimeError(f"no relphot.night row for night_id={night_id}")
    return row[0]


def baseline_of(flux: np.ndarray) -> float:
    """Upper median of the finite flux, as app.js: sorted[floor(n / 2)]."""
    finite = np.sort(flux[np.isfinite(flux)])
    if finite.size == 0:
        raise RuntimeError("no finite flux")
    baseline = float(finite[finite.size // 2])
    if not baseline > 0:
        raise RuntimeError(f"baseline must be positive, got {baseline}")
    return baseline


def running_median(x: np.ndarray, y: np.ndarray, box: int):
    """Port of runningMedian in app.js: symmetric window, shrinking at the ends."""
    order = np.argsort(x, kind="stable")
    x = x[order]
    y = y[order]
    n = x.size
    if n < 2:
        return np.empty(0), np.empty(0)
    h0 = 0.5 if box % 2 == 0 else 0.0
    xc_out: list[float] = []
    med_out: list[float] = []
    c = h0
    while c <= n - 1 - h0:
        size = min(box, int(2 * c + 1), int(2 * (n - 1 - c) + 1))
        half = (size - 1) / 2
        lo = int(c - half)
        hi = int(c + half)
        med_out.append(float(np.median(y[lo : hi + 1])))
        if float(c).is_integer():
            xc_out.append(float(x[int(c)]))
        else:
            xc_out.append(float((x[int(c - 0.5)] + x[int(c + 0.5)]) / 2))
        c += 1
    return np.array(xc_out), np.array(med_out)


def running_median_full_box(n: int, box: int) -> np.ndarray:
    """True where running_median's window for n points has the full box (size == box)."""
    if n < 2:
        return np.zeros(0, dtype=bool)
    h0 = 0.5 if box % 2 == 0 else 0.0
    flags: list[bool] = []
    c = h0
    while c <= n - 1 - h0:
        size = min(box, int(2 * c + 1), int(2 * (n - 1 - c) + 1))
        flags.append(size == box)
        c += 1
    return np.array(flags, dtype=bool)


def trapezoid_model(t_h: np.ndarray, depth: float, t14_h: float, ingress_frac: float):
    """Baseline-normalised model 1 - depth * shape, as trapezoidShape in app.js."""
    t14 = t14_h / 24.0
    tau = max(ingress_frac * t14, 1e-3 * t14)
    shape = np.clip((t14 / 2 - np.abs(t_h / 24.0)) / tau, 0.0, 1.0)
    return 1.0 - depth * shape


def load_curve(cur, target: Target) -> Curve:
    bjd, flux, flux_err = fetch_lightcurve(cur, target)
    tc, depth, t14_h, ingress_frac = fetch_fit(cur, target)
    date = fetch_night_date(cur, target.night_id)
    baseline = baseline_of(flux)

    keep = np.isfinite(bjd) & np.isfinite(flux) & (flux > 0)
    x = (bjd[keep] - tc) * 24.0
    rel = flux[keep] / baseline
    rel_err = flux_err[keep] / baseline
    if x.size == 0:
        raise RuntimeError(f"{target.name}: no points with finite time and flux > 0")

    xc, med = running_median(x, rel, RUNNING_MEDIAN_BOX)
    med_full = running_median_full_box(x.size, RUNNING_MEDIAN_BOX)
    if med_full.size != xc.size:
        raise RuntimeError(f"{target.name}: running median bookkeeping mismatch")
    xg = np.linspace(-T14_SPAN * t14_h, T14_SPAN * t14_h, N_MODEL_SAMPLES)
    mg = trapezoid_model(xg, depth, t14_h, ingress_frac)
    res = rel - trapezoid_model(x, depth, t14_h, ingress_frac)
    res_mean = float(np.mean(res))
    res_p16, res_p84 = (float(v) for v in np.percentile(res, [16, 84]))

    base = target.name.lower().replace(" ", "").replace("-", "")
    stem = f"{base}_{date}"
    return Curve(
        name=target.name,
        stem=stem,
        n=int(x.size),
        baseline=baseline,
        depth=depth,
        t14_h=t14_h,
        ingress_frac=ingress_frac,
        x=x,
        rel=rel,
        rel_err=rel_err,
        xc=xc,
        med=med,
        med_full=med_full,
        xg=xg,
        mg=mg,
        res=res,
        res_mean=res_mean,
        res_p16=res_p16,
        res_p84=res_p84,
    )


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "text.color": "black",
            "axes.labelcolor": "black",
            "axes.edgecolor": "black",
            "axes.facecolor": "white",
            "axes.grid": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "xtick.color": "black",
            "ytick.color": "black",
            "ps.fonttype": 42,  # Embed TrueType fonts cleanly in EPS
        }
    )


def style_axes(ax) -> None:
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.75)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(0.8)
    ax.tick_params(
        which="major",
        direction="out",
        top=False,
        right=False,
        bottom=True,
        left=True,
        color="black",
        labelcolor="black",
    )


def draw_light_curve(ax, c: Curve) -> None:
    has_err = np.isfinite(c.rel_err)
    ax.errorbar(
        c.x[has_err],
        c.rel[has_err],
        yerr=c.rel_err[has_err],
        fmt="none",
        ecolor=LC_COLOR,
        elinewidth=0.75,
        capsize=1.5,
        capthick=0.75,
        zorder=2,
    )
    ax.plot(
        c.x,
        c.rel,
        linestyle="none",
        marker="o",
        ms=3.75,
        mec="none",
        color=LC_COLOR,
        zorder=2,
    )

    # Running median: solid over the full-box span, dashed at the shrunken ends
    # (dashed parts share the solid part's end points).
    full_idx = np.flatnonzero(c.med_full)
    if full_idx.size:
        a, b = int(full_idx[0]), int(full_idx[-1])
        ax.plot(
            c.xc[a : b + 1],
            c.med[a : b + 1],
            color=MEDIAN_COLOR,
            lw=1.5,
            ls="-",
            zorder=3,
        )
        dashed_parts = [slice(0, a + 1), slice(b, None)]
    else:
        dashed_parts = [slice(None)]
    for part in dashed_parts:
        if c.xc[part].size > 1:
            ax.plot(
                c.xc[part],
                c.med[part],
                color=MEDIAN_COLOR,
                lw=1.5,
                ls="--",
                zorder=3,
            )

    ax.plot(c.xg, c.mg, color=MODEL_COLOR, lw=1.5, ls="-", zorder=4)


def draw_residuals(ax, c: Curve) -> None:
    has_err = np.isfinite(c.rel_err)
    ax.errorbar(
        c.x[has_err],
        c.res[has_err],
        yerr=c.rel_err[has_err],
        fmt="none",
        ecolor=RES_ERR_COLOR,
        elinewidth=0.75,
        capsize=0,
        zorder=2,
    )
    ax.plot(
        c.x,
        c.res,
        linestyle="none",
        marker="o",
        ms=3.75,
        mec="none",
        color=RES_POINT_COLOR,
        zorder=2,
    )
    ax.axhline(0.0, color="#808080", lw=0.75, ls="-", zorder=1)
    ax.axhline(c.res_mean, color=RES_MEAN_COLOR, lw=1.2, ls="--", zorder=1)
    ax.axhline(c.res_p16, color=RES_PCT_COLOR, lw=0.75, ls="--", zorder=1)
    ax.axhline(c.res_p84, color=RES_PCT_COLOR, lw=0.75, ls="--", zorder=1)

    err = np.where(has_err, c.rel_err, 0.0)
    lo = min(0.0, float(np.min(c.res - err)), c.res_p16, c.res_mean)
    hi = max(0.0, float(np.max(c.res + err)), c.res_p84, c.res_mean)
    pad = 0.05 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)


def draw_column(fig, top_spec, bottom_spec, c: Curve) -> None:
    ax_lc = fig.add_subplot(top_spec)
    ax_res = fig.add_subplot(bottom_spec, sharex=ax_lc)
    draw_light_curve(ax_lc, c)
    draw_residuals(ax_res, c)
    style_axes(ax_lc)
    style_axes(ax_res)
    ax_lc.tick_params(labelbottom=False)
    ax_lc.set_ylabel(YLABEL)
    ax_res.set_ylabel(RES_YLABEL)
    ax_res.set_xlabel(XLABEL)


def save(fig, outdir: Path, stem: str) -> list[Path]:
    pdf_path = outdir / f"{stem}.pdf"
    eps_path = outdir / f"{stem}.eps"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(eps_path, format="eps", bbox_inches="tight")
    return [pdf_path, eps_path]


def print_stats(c: Curve) -> None:
    print(
        f"{c.name}: n={c.n} baseline={c.baseline:.6g} depth={c.depth:.6g} "
        f"t14_h={c.t14_h:.6g} ingress_frac={c.ingress_frac:.6g} "
        f"residual mean={c.res_mean:.6g} P16={c.res_p16:.6g} P84={c.res_p84:.6g}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot ROBO43 known-planet transits (read-only DB access)."
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help="output directory (created if missing)",
    )
    parser.add_argument(
        "--det",
        action="append",
        type=parse_target,
        metavar="obj_id:night_id:det_id:name",
        help="target to plot; repeat for several (default: WASP-4 b and WASP-145 A b)",
    )
    args = parser.parse_args(argv)
    targets = args.det if args.det else [parse_target(t) for t in DEFAULT_TARGETS]

    args.outdir.mkdir(parents=True, exist_ok=True)

    conn = connect()
    try:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute("SET search_path TO relphot, public")
            curves = [load_curve(cur, t) for t in targets]
    finally:
        conn.close()

    setup_style()

    for c in curves:
        fig = plt.figure(figsize=SINGLE_FIGSIZE)
        gs = fig.add_gridspec(2, 1, height_ratios=HEIGHT_RATIOS, hspace=HSPACE)
        draw_column(fig, gs[0, 0], gs[1, 0], c)
        fig.align_ylabels()
        paths = save(fig, args.outdir, c.stem)
        plt.close(fig)
        print_stats(c)
        for p in paths:
            print(f"  wrote {p}")

    fig = plt.figure(figsize=COMBINED_FIGSIZE)
    gs = fig.add_gridspec(
        2, len(curves), height_ratios=HEIGHT_RATIOS, hspace=HSPACE, wspace=0.32
    )
    for i, c in enumerate(curves):
        draw_column(fig, gs[0, i], gs[1, i], c)
    fig.align_ylabels()
    combined_stem = "robo43_known_transits"
    paths = save(fig, args.outdir, combined_stem)
    plt.close(fig)
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
