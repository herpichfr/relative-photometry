#!/usr/bin/env python
"""make_synthetic_night.py PROD_NIGHT_DIR RAW_DIR OUT_DIR [--block 4] [--use 3] [--suffix _c90] [--inherit auto|yes|no]

Build a synthetic relphot night from a production ROBO43 night (read-only inputs):
blocks of ``--block`` consecutive raw frames (grid by raw index, ``raw_idx // block``); the first ``--use``
frames of each block are combined into one synthetic frame, the rest are skipped.

  PROD_NIGHT_DIR  e.g. /mnt/sto01/ROBO43/reduced/20250909 (relphot/night.npz, relphot/ref_frames.csv,
                  psf/psf_faint_zp.csv, psf/psf_work/log/finalize.log, psf/psf_work/psfex/*.psf)
  RAW_DIR         e.g. /mnt/sto01/ROBO43/raw/20250909 (only the headers of frames absent from the night are read,
                  to give the reason)
  OUT_DIR         must be under /ssdsto1/data/tmp/test_cadence or /ssdsto1/data/mnt/cadence_smoke

Writes OUT_DIR/relphot/night.npz, OUT_DIR/psf/psf_faint_zp.csv, OUT_DIR/psf/<stem>_proc.fits (symlink to the first
member's production proc.fits), OUT_DIR/psf/psf_work/psfex/<stem>.psf (symlink to the first member's PSFEx model, the
proxy of the local PSF), OUT_DIR/blocks.csv.

Validation mode (--block 1 --use 1, --inherit auto -> no): every frame of the production night.npz is kept, nothing is
combined, the arrays are copied, and the written night.npz is checked to equal the production one (SELF_CHECK).

Block drop rule (--inherit yes, the default for use > 1): a block is dropped when a combined member is absent from the
night (raw frame missing / VALID=False / excluded, PSF frame_fail) or was cut by the production frame-quality step
(ref_frames.csv kept = 0). relphot then re-runs its own quality cut on the synthetic night.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cadence_common import assert_safe_out  # noqa: E402

BAD_BITS = 32 | 128  # PSF fit failed / flux non-finite or <= 0
IDX_RE = re.compile(r"_(\d{4})_proc\.fits$")
ARRAY_KEYS = ("ra", "dec", "x", "y", "frame_x", "frame_y", "flux", "fluxerr", "fwhm", "snr", "background",
              "flags", "presence")


def nanmean0(a: np.ndarray, axis: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def raw_reason(raw_dir: Path, idx: int) -> str:
    """Why raw frame ``idx`` is not in the night: from the raw header (VALID, EXPTIME), else 'no raw file'."""
    files = sorted(raw_dir.glob(f"*_{idx:04d}.fits"))
    if not files:
        return "no raw file"
    try:
        from astropy.io import fits

        h = fits.getheader(files[0], 0)
    except Exception as exc:  # unreadable header
        return f"raw header unreadable ({type(exc).__name__})"
    if h.get("VALID") is False:
        return "raw VALID=False"
    exp = h.get("EXPTIME")
    if exp is not None and abs(float(exp) - 30.0) > 0.5:
        return f"raw EXPTIME={float(exp):g} s excluded"
    return "raw present, not reduced"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prod_dir")
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--block", type=int, default=4, help="raw frames per block (default 4)")
    ap.add_argument("--use", type=int, default=3, help="leading frames of a block that are combined (default 3)")
    ap.add_argument("--suffix", default="", help="appended to the first member's stem to name a synthetic frame")
    ap.add_argument("--inherit", choices=("auto", "yes", "no"), default="auto",
                    help="inherit the production quality cut (auto: no for block 1 / use 1, else yes)")
    args = ap.parse_args()
    if not 1 <= args.use <= args.block:
        ap.error("need 1 <= use <= block")
    inherit = {"yes": True, "no": False, "auto": not (args.block == 1 and args.use == 1)}[args.inherit]
    validation = args.block == 1 and args.use == 1

    prod = Path(args.prod_dir)
    raw_dir = Path(args.raw_dir)
    out = assert_safe_out(args.out_dir)
    (out / "relphot").mkdir(parents=True, exist_ok=True)
    (out / "psf" / "psf_work" / "psfex").mkdir(parents=True, exist_ok=True)

    # ---- production inputs (read-only)
    with np.load(prod / "relphot" / "night.npz", allow_pickle=False) as d:
        arr = {k: d[k] for k in ARRAY_KEYS}
        meta = json.loads(str(d["frame_meta_json"]))
        reports = json.loads(str(d["reports_json"]))
        config_json = str(d["config_json"])
        master_col = int(d["master_frame_index"])
        n_before = int(d["n_stars_before_cut"])
        n_after = int(d["n_stars_after_cut"])
    n_frames = len(meta)
    stems, idxs = [], []
    for m in meta:
        name = Path(m["file"]).name
        mt = IDX_RE.search(name)
        if not mt:
            raise SystemExit(f"cannot read the raw index from {name}")
        stems.append(name[: -len("_proc.fits")])
        idxs.append(int(mt.group(1)))
    col_of = {i: c for c, i in enumerate(idxs)}
    stem_of = {i: s for i, s in zip(idxs, stems)}
    proc_idx = {int(IDX_RE.search(p.name).group(1)) for p in (prod / "psf").glob("*_proc.fits")}

    fails = set()
    flog = prod / "psf" / "psf_work" / "log" / "finalize.log"
    if flog.is_file():
        fails = set(re.findall(r"^frame_fail: (\S+)\s*$", flog.read_text(), re.M))
    fail_idx = {int(re.search(r"_(\d{4})$", s).group(1)) for s in fails}

    quality: dict[int, str] = {}  # raw idx -> reason, only the frames the production quality step cut
    with (prod / "relphot" / "ref_frames.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            if int(row["kept"]) == 0:
                quality[int(IDX_RE.search(row["file"]).group(1))] = (row.get("reason") or "cut").strip()

    zp_rows: dict[str, dict] = {}
    zp_path = prod / "psf" / "psf_faint_zp.csv"
    with zp_path.open(newline="") as fh:
        rd = csv.DictReader(fh)
        zp_fields = list(rd.fieldnames or [])
        for row in rd:
            zp_rows[row["stem"]] = row

    # ---- block grid by raw index
    max_idx = max(max(idxs), max(proc_idx) if proc_idx else 0)
    n_blocks = max_idx // args.block + 1
    blocks = []  # dicts: block, members, skipped, status, reason
    for k in range(n_blocks):
        members = [k * args.block + j for j in range(args.use)]
        skipped = [k * args.block + j for j in range(args.use, args.block)]
        reasons = []  # (class, text)
        for i in members:
            if i not in col_of:
                if i in fail_idx:
                    reasons.append(("PSF frame_fail", f"{i}: PSF frame_fail"))
                elif i in proc_idx:
                    reasons.append(("in proc but not in night.npz", f"{i}: in proc but not in night.npz"))
                else:
                    why = raw_reason(raw_dir, i)
                    reasons.append((f"absent: {why}", f"{i}: absent ({why})"))
            elif inherit and i in quality:
                reasons.append(("production quality cut", f"{i}: production quality cut ({quality[i]})"))
        blocks.append(dict(block=k, members=members, skipped=skipped, classes=[c for c, _ in reasons],
                           status="dropped" if reasons else "kept", reason=" | ".join(t for _, t in reasons)))
    kept_blocks = [b for b in blocks if b["status"] == "kept"]
    if not kept_blocks:
        raise SystemExit("no block survives")

    # ---- combine
    S = arr["flux"].shape[0]
    nB = len(kept_blocks)
    flux = np.full((S, nB, 1), np.nan, np.float32)
    fluxerr = np.full((S, nB, 1), np.nan, np.float32)
    fwhm = np.full((S, nB), np.nan, np.float32)
    snr = np.full((S, nB), np.nan, np.float32)
    background = np.full((S, nB), np.nan, np.float32)
    flags = np.full((S, nB), -1, np.int32)
    frame_x = np.full((S, nB), np.nan, np.float64)
    frame_y = np.full((S, nB), np.nan, np.float64)
    new_meta, new_reports, zp_out = [], [], []
    for b_i, b in enumerate(kept_blocks):
        cols = [col_of[i] for i in b["members"]]
        first = stems[cols[0]]
        new_stem = first + args.suffix
        new_file = str(out / "psf" / f"{new_stem}_proc.fits")
        b["out_frame_index"] = b_i
        b["synthetic_stem"] = new_stem
        if args.use == 1:
            c = cols[0]
            flux[:, b_i, :] = arr["flux"][:, c, :]
            fluxerr[:, b_i, :] = arr["fluxerr"][:, c, :]
            fwhm[:, b_i] = arr["fwhm"][:, c]
            snr[:, b_i] = arr["snr"][:, c]
            background[:, b_i] = arr["background"][:, c]
            flags[:, b_i] = arr["flags"][:, c]
            frame_x[:, b_i] = arr["frame_x"][:, c]
            frame_y[:, b_i] = arr["frame_y"][:, c]
        else:
            F = arr["flux"][:, cols, 0].astype(np.float64)
            E = arr["fluxerr"][:, cols, 0].astype(np.float64)
            fl = arr["flags"][:, cols]
            absent = (fl == -1).any(axis=1)
            bad = ((fl & BAD_BITS) != 0).any(axis=1) | absent
            orf = np.bitwise_or.reduce(fl, axis=1)
            fs = F.sum(axis=1)
            es = np.sqrt((E ** 2).sum(axis=1))
            fs[bad] = np.nan
            es[bad] = np.nan
            flux[:, b_i, 0] = fs
            fluxerr[:, b_i, 0] = es
            with np.errstate(invalid="ignore", divide="ignore"):
                snr[:, b_i] = np.where(es > 0, fs / es, np.nan)
            flags[:, b_i] = np.where(absent, -1, orf)
            for dst, key in ((fwhm, "fwhm"), (background, "background"), (frame_x, "frame_x"),
                             (frame_y, "frame_y")):
                v = nanmean0(arr[key][:, cols].astype(np.float64), axis=1)
                v[absent] = np.nan
                dst[:, b_i] = v
            snr[absent, b_i] = np.nan
        ms = [meta[c] for c in cols]
        m0 = dict(ms[0])
        if args.use > 1:
            m0["exptime"] = float(sum(m["exptime"] for m in ms))
            m0["jd_utc"] = float(np.mean([m["jd_utc"] for m in ms]))
            m0["bjd_tdb"] = float(np.mean([m["bjd_tdb"] for m in ms]))
            air = [m["airmass"] for m in ms if m["airmass"] is not None]
            m0["airmass"] = float(np.mean(air)) if air else None
            m0["median_fwhm"] = float(nanmean0(np.array([m["median_fwhm"] for m in ms], float), 0))
            m0["n_sources"] = int(round(np.mean([m["n_sources"] for m in ms])))
        m0["file"] = new_file
        new_meta.append(m0)
        r0 = dict(reports[cols[0]])
        r0["file"] = new_file
        if args.use > 1:
            rs = [reports[c] for c in cols]
            r0["n_sources"] = int(round(np.mean([r["n_sources"] for r in rs])))
            r0["n_matched_to_master"] = int(round(np.mean([r["n_matched_to_master"] for r in rs])))
            r0["match_fraction"] = float(np.mean([r["match_fraction"] for r in rs]))
            r0["median_sep_arcsec"] = float(nanmean0(np.array([r["median_sep_arcsec"] for r in rs], float), 0))
        new_reports.append(r0)
        # psf_faint_zp.csv row: first member's row, psf_fwhm = mean of the members'
        row = dict(zp_rows.get(first, {k: "" for k in zp_fields}))
        row["stem"] = new_stem
        if args.use > 1:
            vals = []
            for c in cols:
                try:
                    v = float(zp_rows[stems[c]]["psf_fwhm"])
                except (KeyError, ValueError):
                    continue
                if np.isfinite(v):
                    vals.append(v)
            row["psf_fwhm"] = repr(float(np.mean(vals))) if vals else ""
        zp_out.append(row)
        b["t_mid_bjd"] = m0["bjd_tdb"]
        b["member_stems"] = ";".join(stems[c] for c in cols)

    # master frame: the block holding the production master frame
    master_idx_raw = idxs[master_col]
    new_master = next((b["out_frame_index"] for b in kept_blocks if master_idx_raw in b["members"]), None)
    if new_master is None:
        tm = meta[master_col]["bjd_tdb"]
        new_master = int(np.argmin([abs(m["bjd_tdb"] - tm) for m in new_meta]))
        print(f"WARNING: the production master frame (raw idx {master_idx_raw}) is not in a kept block; "
              f"using the nearest synthetic frame {new_master}")

    # ---- write
    np.savez(
        out / "relphot" / "night.npz",
        ra=arr["ra"], dec=arr["dec"], x=arr["x"], y=arr["y"],
        frame_x=frame_x, frame_y=frame_y, flux=flux, fluxerr=fluxerr, fwhm=fwhm, snr=snr,
        background=background, flags=flags, presence=arr["presence"],
        master_frame_index=np.int64(new_master),
        n_stars_before_cut=np.int64(n_before), n_stars_after_cut=np.int64(n_after),
        frame_meta_json=json.dumps(new_meta), reports_json=json.dumps(new_reports), config_json=config_json,
    )
    # side files
    psf_dir = out / "psf"
    for b in kept_blocks:
        first = stem_of[b["members"][0]]
        for link, target in (
            (psf_dir / f"{b['synthetic_stem']}_proc.fits", prod / "psf" / f"{first}_proc.fits"),
            (psf_dir / "psf_work" / "psfex" / f"{b['synthetic_stem']}.psf",
             prod / "psf" / "psf_work" / "psfex" / f"{first}.psf"),
        ):
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(target)
    with (psf_dir / "psf_faint_zp.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=zp_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(zp_out)
    with (out / "blocks.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block", "members_raw_idx", "skipped_raw_idx", "status", "reason", "out_frame_index",
                    "synthetic_stem", "t_mid_bjd_tdb", "member_stems"])
        for b in blocks:
            w.writerow([b["block"], ";".join(map(str, b["members"])), ";".join(map(str, b["skipped"])),
                        b["status"], b["reason"], b.get("out_frame_index", ""), b.get("synthetic_stem", ""),
                        f"{b['t_mid_bjd']:.7f}" if "t_mid_bjd" in b else "", b.get("member_stems", "")])

    # ---- summary
    dropped = [b for b in blocks if b["status"] == "dropped"]
    cls = {}
    for b in dropped:
        for key in b["classes"]:
            cls[key] = cls.get(key, 0) + 1
    print(f"night {prod.name}: {n_frames} production frames, {S} stars; block {args.block} use {args.use} "
          f"inherit={inherit}")
    print(f"blocks: {len(blocks)} total, {len(kept_blocks)} kept, {len(dropped)} dropped; "
          f"drop reasons (member counts): {cls}")
    print(f"synthetic night: {S} stars x {nB} frames, master frame {new_master}; wrote {out}")

    # ---- validation self-check
    if validation:
        bad = []
        with np.load(out / "relphot" / "night.npz", allow_pickle=False) as d2:
            for k in ARRAY_KEYS:
                a, bb = arr[k], d2[k]
                if a.shape != bb.shape or a.dtype != bb.dtype or not np.array_equal(a, bb, equal_nan=a.dtype.kind == "f"):
                    bad.append(k)
            m2 = json.loads(str(d2["frame_meta_json"]))
            r2 = json.loads(str(d2["reports_json"]))
            if int(d2["master_frame_index"]) != master_col:
                bad.append("master_frame_index")
        for a, bb in zip(meta, m2):
            if {k: v for k, v in a.items() if k != "file"} != {k: v for k, v in bb.items() if k != "file"}:
                bad.append("frame_meta")
                break
        for a, bb in zip(reports, r2):
            if {k: v for k, v in a.items() if k != "file"} != {k: v for k, v in bb.items() if k != "file"}:
                bad.append("reports")
                break
        if len(m2) != len(meta) or len(r2) != len(reports):
            bad.append("frame count")
        if bad:
            print(f"SELF_CHECK DIFFERENT: {sorted(set(bad))}")
            return 1
        print("SELF_CHECK identical to the production night.npz (file paths excepted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
