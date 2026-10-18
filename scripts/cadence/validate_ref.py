#!/usr/bin/env python
"""validate_ref.py --prod-dir /mnt/sto01/ROBO43/reduced/<N> --ref-dir <test_cadence>/<N>/ref/relphot --stem <stem>

Validation gate of the cadence test: the block-1 (validation) night, run through the unchanged chain, must reproduce
the production relphot outputs of the same night. Compares night.npz, ref.npz, lc/<stem>.npz, _members.npz, the
lightcurves / starstats / search_metrics parquet tables, the lc/*.csv, ref_*.csv tables, susp_transits/candidates.csv and
the clip summary. Numbers: identical, or close (rtol 1e-5, atol 1e-8, NaN == NaN); the catalogue-derived search columns
(known_*, gaia_id, neighbour_sep_arcsec, max_dilutable_depth) only warn. Prints PASS / FAIL / WARN lines and the first
differences; "VALIDATION PASS" and exit 0 only when no item fails.

Code-drift check (done when this script was written): production ran at git HEAD 73154f0 (psf/PROVENANCE.txt); `git diff
73154f0..HEAD -- src scripts/psf` touches only src/relphot/web/static/{app.js,index.html,style.css}, none of which the
chain imports.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RTOL, ATOL = 1e-5, 1e-8
CATALOG_COLS = {"gaia_id", "neighbour_sep_arcsec", "max_dilutable_depth"}


def is_catalog_col(c: str) -> bool:
    return c in CATALOG_COLS or c.startswith("known_")


def cmp_array(name: str, a: np.ndarray, b: np.ndarray) -> tuple[str, str]:
    """('identical'|'close'|'FAIL', detail) for two arrays."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return "FAIL", f"{name}: shape {a.shape} vs {b.shape}"
    if a.dtype.kind in "fc":
        if np.array_equal(a, b, equal_nan=True):
            return "identical", ""
        if np.allclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True):
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.nanmax(np.abs(a - b) / np.maximum(np.abs(b), ATOL))
            return "close", f"{name}: max rel diff {rel:.2e}"
        bad = np.argwhere(~np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True))
        ex = ", ".join(f"{tuple(i)}: {a[tuple(i)]!r} vs {b[tuple(i)]!r}" for i in bad[:3])
        return "FAIL", f"{name}: {len(bad)} differing values, first {ex}"
    if np.array_equal(a, b):
        return "identical", ""
    bad = np.argwhere(a != b)
    ex = ", ".join(f"{tuple(i)}: {a[tuple(i)]!r} vs {b[tuple(i)]!r}" for i in bad[:3])
    return "FAIL", f"{name}: {len(bad)} differing values, first {ex}"


def cmp_npz(label: str, ref_path: Path, prod_path: Path, skip=()) -> list[tuple[str, str]]:
    out = []
    if not ref_path.is_file() or not prod_path.is_file():
        return [("FAIL", f"{label}: missing {ref_path if not ref_path.is_file() else prod_path}")]
    with np.load(ref_path, allow_pickle=False) as r, np.load(prod_path, allow_pickle=False) as p:
        if set(r.files) != set(p.files):
            out.append(("FAIL", f"{label}: keys differ: only ref {sorted(set(r.files) - set(p.files))}, "
                                f"only production {sorted(set(p.files) - set(r.files))}"))
        worst, notes = "identical", []
        for k in sorted(set(r.files) & set(p.files)):
            if k in skip:
                continue
            st, det = cmp_array(f"{label}[{k}]", r[k], p[k])
            if st == "FAIL":
                out.append(("FAIL", det))
            elif st == "close":
                worst = "close"
                notes.append(det)
        if not any(s == "FAIL" for s, _ in out):
            out.append(("PASS", f"{label}: {'identical' if worst == 'identical' else 'close (' + '; '.join(notes[:3]) + ')'}"))
    return out


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def cmp_table(label: str, ref_path: Path, prod_path: Path) -> list[tuple[str, str]]:
    if not ref_path.is_file() or not prod_path.is_file():
        return [("FAIL", f"{label}: missing {ref_path if not ref_path.is_file() else prod_path}")]
    r, p = read_table(ref_path), read_table(prod_path)
    out = []
    if list(r.columns) != list(p.columns):
        out.append(("FAIL", f"{label}: columns differ: {sorted(set(r.columns) ^ set(p.columns))}"))
        return out
    if len(r) != len(p):
        return out + [("FAIL", f"{label}: {len(r)} rows vs {len(p)}")]
    fails, warns, close = [], [], []
    for c in r.columns:
        a, b = r[c], p[c]
        if a.dtype.kind in "fiub" and b.dtype.kind in "fiub":
            st, det = cmp_array(f"{label}[{c}]", a.to_numpy(float), b.to_numpy(float))
        else:
            eq = ((a == b) | (a.isna() & b.isna())).to_numpy()
            if eq.all():
                st, det = "identical", ""
            else:
                i = int(np.argmin(eq))
                st, det = "FAIL", f"{label}[{c}]: {int((~eq).sum())} differing values, first row {i}: {a.iloc[i]!r} vs {b.iloc[i]!r}"
        if st == "FAIL":
            (warns if is_catalog_col(c) else fails).append(det)
        elif st == "close":
            close.append(det)
    for d in fails:
        out.append(("FAIL", d))
    for d in warns:
        out.append(("WARN", d + " (catalogue column)"))
    if not fails:
        out.append(("PASS", f"{label}: {len(r)} rows, " + ("identical" if not close and not warns else
                                                         f"close ({'; '.join(close[:2])})" if not warns else "differs only in catalogue columns")))
    return out


def cmp_night_npz(ref_path: Path, prod_path: Path) -> list[tuple[str, str]]:
    out = cmp_npz("night.npz", ref_path, prod_path, skip=("frame_meta_json", "reports_json"))
    with np.load(ref_path, allow_pickle=False) as r, np.load(prod_path, allow_pickle=False) as p:
        for key in ("frame_meta_json", "reports_json"):
            a, b = json.loads(str(r[key])), json.loads(str(p[key]))
            strip = lambda L: [{k: v for k, v in d.items() if k != "file"} for d in L]  # noqa: E731
            if strip(a) == strip(b) and [Path(d["file"]).name for d in a] == [Path(d["file"]).name for d in b]:
                out.append(("PASS", f"night.npz[{key}]: identical (directory of 'file' excepted)"))
            else:
                i = next((i for i, (x, y) in enumerate(zip(strip(a), strip(b))) if x != y), -1)
                out.append(("FAIL", f"night.npz[{key}]: differs at entry {i}"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prod-dir", required=True, help="production night dir, e.g. /mnt/sto01/ROBO43/reduced/20250909")
    ap.add_argument("--ref-dir", required=True, help="the validation run's relphot dir")
    ap.add_argument("--stem", required=True, help="light-curve stem (wasp4_psf / wasp145_psf)")
    args = ap.parse_args()
    prod = Path(args.prod_dir) / "relphot"
    ref = Path(args.ref_dir)
    st = args.stem
    results: list[tuple[str, str]] = []
    results += cmp_night_npz(ref / "night.npz", prod / "night.npz")
    results += cmp_npz("ref.npz", ref / "ref.npz", prod / "ref.npz")
    results += cmp_npz(f"lc/{st}.npz", ref / "lc" / f"{st}.npz", prod / "lc" / f"{st}.npz")
    results += cmp_npz(f"lc/{st}_members.npz", ref / "lc" / f"{st}_members.npz", prod / "lc" / f"{st}_members.npz")
    for t in (f"{st}_lightcurves.parquet", f"{st}_starstats.parquet", f"{st}_search_metrics.parquet",
              f"{st}_comparison.csv", f"{st}_decorrelation.csv", f"{st}_clipped_epochs.csv"):
        results += cmp_table(f"lc/{t}", ref / "lc" / t, prod / "lc" / t)
    for t in ("ref_frames.csv", "ref_reference.csv", "ref_tiles.csv"):
        results += cmp_table(t, ref / t, prod / t)
    results += cmp_table("lc/susp_transits/candidates.csv", ref / "lc" / "susp_transits" / "candidates.csv",
                         prod / "lc" / "susp_transits" / "candidates.csv")
    try:
        a = json.loads((ref / "lc" / f"{st}_clip_summary.json").read_text())
        b = json.loads((prod / "lc" / f"{st}_clip_summary.json").read_text())
        results.append(("PASS" if a == b else "FAIL", f"lc/{st}_clip_summary.json: {'identical' if a == b else f'{a} vs {b}'}"))
    except (OSError, ValueError) as exc:
        results.append(("FAIL", f"clip summary: {exc}"))
    for status, msg in results:
        print(f"{status:5s} {msg}")
    n_fail = sum(s == "FAIL" for s, _ in results)
    n_warn = sum(s == "WARN" for s, _ in results)
    print(f"{args.prod_dir}: {len(results)} checks, {n_fail} FAIL, {n_warn} WARN")
    print("VALIDATION PASS" if n_fail == 0 else "VALIDATION FAIL")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
