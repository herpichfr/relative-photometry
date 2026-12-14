#!/usr/bin/env python
"""metrics.py -- comparison metrics of the cadence test (plan step 5), CSV files in --out
(default /ssdsto1/data/tmp/test_cadence/metrics). Read-only everywhere except the CSVs: the databases are opened in a
read-only session; the production database is only used for read-only SELECTs (person labels, the T80S benchmark).

  known_transits.csv           item 1: WASP-4 b / WASP-145 A b in the production database (prod_db), the validation run
                               (ref) and the synthetic run (c90): detected?, SNR, tier, flags, auto verdict, fitted
                               depth / T14 / tc +- errors, literature, points in transit and at ingress / egress
  precision_<N>_stars.csv      item 2: per star rms (MAD, fractional), expected noise, error-inflation factor, rms of
                               30-min bin means, ref vs c90
  precision_summary.csv        item 2: the same per 1-mag bin and for the brightest comparison-star bin; white-noise
                               expectations: rms ratio c90/ref = 1/sqrt(3); 30-min-bin rms ratio c90/ref = sqrt(4/3)
                               (3 of every 4 frames are used); a larger / smaller ratio means red noise
  detections_<N>_<run>.csv     item 3: search candidates of a run with the cross-match to the other run and the verdicts
                               of that run's database; detections_summary.csv has the counts
  auto_reject_counts.csv       item 3: transit events per source (prod_db, ref_db, c90_db): search events, those nobody decided
                               on that an automatic rule rejected (by reason class), person-rejected, confirmed, open
  person_rejected_fate.csv     item 3: the events of the production database that a person decided on (REJECTED /
                               CONFIRMED) and whether they survive in ref and c90 (+ person_rejected_fate_summary.csv)
  benchmark_nights.csv         item 4: the same quantities for every T80S MC0087 night (production database) and for the
                               two ROBO43 nights (prod_db / ref_db / c90_db): bright floor, detections per 1000 stars per
                               hour, auto-reject fraction and reason mix; benchmark_shortest_t14.csv: shortest T14 per
                               depth bin
Event matching everywhere: same star (RA/Dec within 2 arcsec) and |dtc| < T14/2 of the event being matched.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cadence_common as cc  # noqa: E402

REASON_KEYS = {  # substring (lower case) -> class
    "too many similar": "COINCIDENCE", "psf systematic": "PSF_SYSTEMATIC", "data gap": "DATA_GAP",
    "edge outlier": "EDGE_OUTLIER", "no dip": "NO_DIP", "no baseline": "NO_BASELINE", "variability": "VARIABILITY",
}
CLASSES = list(REASON_KEYS.values())


def mad_sigma(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size > 1 else float("nan")


def reason_classes(txt) -> list[str]:
    if not isinstance(txt, str) or not txt:
        return []
    low = txt.lower()
    got = [c for k, c in REASON_KEYS.items() if k in low]
    return got or ["OTHER"]


def cur_df(cur) -> pd.DataFrame:
    cols = [d.name for d in cur.description]
    return pd.DataFrame(cur.fetchall(), columns=cols)


def num(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == object:
            try:
                df[c] = pd.to_numeric(df[c])
            except (TypeError, ValueError):
                pass
    return df


# ------------------------------------------------------------------ data access
class RunData:
    def __init__(self, name, rdir: Path, stem: str, night: str):
        lc = Path(rdir) / "lc"
        self.name, self.night, self.stem = name, night, stem
        self.stars = pd.read_parquet(lc / f"{stem}_starstats.parquet")
        self.sm = pd.read_parquet(lc / f"{stem}_search_metrics.parquet")
        self.lcs = pd.read_parquet(lc / f"{stem}_lightcurves.parquet", columns=["star_id", "bjd_tdb", "lc", "lc_err"])
        self.n_frames = int(np.load(Path(rdir) / "ref.npz", allow_pickle=False)["frame_kept"].sum())
        t = np.sort(self.lcs["bjd_tdb"].unique())
        self.cadence_s = float(np.median(np.diff(t))) * 86400.0 if t.size > 2 else float("nan")

    def star_at(self, ra, dec, max_arcsec=2.0):
        d_ra = (self.stars["ra"].to_numpy() - ra) * math.cos(math.radians(dec)) * 3600.0
        d_dec = (self.stars["dec"].to_numpy() - dec) * 3600.0
        sep = np.hypot(d_ra, d_dec)
        i = int(np.argmin(sep))
        return int(self.stars["star_id"].iloc[i]) if sep[i] <= max_arcsec else None

    def candidates(self) -> pd.DataFrame:
        s = self.sm[self.sm["transit_candidate"].astype(bool)].copy()
        return s.sort_values("transit_snr", ascending=False)


_EVENT_SQL = (
    "SELECT d.det_id, d.obj_id, o.ra, o.dec, o.gaia_id, d.tc_bjd_tdb, d.duration_h, d.snr, d.depth, d.tier, d.flags, "
    "d.status, d.auto_status, d.auto_reason, d.origin, d.superseded_by, s.tc AS fit_tc, s.tc_err, s.depth AS fit_depth, "
    "s.depth_err, s.t14_h, s.t14_err, s.ingress_frac, s.converged, s.t14_lower_limit, s.incomplete_reason "
    "FROM relphot.detection d JOIN relphot.object o USING (obj_id) JOIN relphot.night n ON n.night_id = d.night_id "
    "LEFT JOIN relphot.transit_shape s USING (det_id) "
    "WHERE n.label = %s AND n.telescope = %s AND d.kind = 'transit' ORDER BY d.det_id"
)


def db_events(conn, label: str, telescope: str = "ROBO43") -> pd.DataFrame:
    if conn is None:
        return pd.DataFrame()
    with conn.cursor() as cur:
        cur.execute(_EVENT_SQL, (label, telescope))
        df = cur_df(cur)
    df = num(df)
    for c in ("ra", "dec", "tc_bjd_tdb", "duration_h", "snr", "depth", "fit_tc", "tc_err", "fit_depth", "depth_err",
              "t14_h", "t14_err", "ingress_frac"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["reason_classes"] = [";".join(reason_classes(t)) for t in df["auto_reason"]] if len(df) else []
    return df


def db_match(dbe: pd.DataFrame, ra, dec, tc, dur_h, origin_search=True):
    """The database event nearest in time for the star at (ra, dec) with |dtc| < max(dur)/2, else None."""
    if dbe is None or dbe.empty or not np.isfinite(tc):
        return None
    d = dbe[dbe["origin"] == "search"] if origin_search else dbe
    sep = np.hypot((d["ra"] - ra) * math.cos(math.radians(dec)), d["dec"] - dec) * 3600.0
    d = d[sep <= 2.0]
    if d.empty:
        return None
    dt = (d["tc_bjd_tdb"] - tc).abs()
    ok = dt < np.maximum(d["duration_h"].fillna(dur_h), dur_h) / 48.0
    if not ok.any():
        return None
    return d.loc[dt[ok].idxmin()]


def match_runs(a: RunData, b: RunData) -> pd.DataFrame:
    """Candidates of run ``a`` with the best counterpart (same star, |dtc| < T14/2) among b's candidates."""
    ca, cb = a.candidates(), b.candidates()
    out = []
    for _, r in ca.iterrows():
        sb = b.star_at(float(r["ra"]), float(r["dec"]))
        hit = None
        if sb is not None:
            rb = cb[cb["star_id"] == sb]
            if not rb.empty:
                rb = rb.iloc[0]
                if abs(float(rb["transit_tc_bjd_tdb"]) - float(r["transit_tc_bjd_tdb"])) < float(r["transit_duration_hours"]) / 48.0:
                    hit = rb
        out.append({"star_id": int(r["star_id"]), "matched": hit is not None,
                    "other_snr": float(hit["transit_snr"]) if hit is not None else np.nan,
                    "other_tc": float(hit["transit_tc_bjd_tdb"]) if hit is not None else np.nan,
                    "other_depth": float(hit["transit_depth"]) if hit is not None else np.nan,
                    "other_duration_h": float(hit["transit_duration_hours"]) if hit is not None else np.nan})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ item 1
def lit_counts(run: RunData, star_id, lit_tc, lit_t14_h):
    d = run.lcs[run.lcs["star_id"] == star_id]
    t = d["bjd_tdb"].to_numpy(float)
    half = lit_t14_h / 48.0
    return {"n_epochs": int(len(t)),
            "n_in_lit_window": int(np.sum(np.abs(t - lit_tc) <= half)),
            "n_ingress_lit_pm15min": int(np.sum(np.abs(t - (lit_tc - half)) <= 0.25 / 24.0)),
            "n_egress_lit_pm15min": int(np.sum(np.abs(t - (lit_tc + half)) <= 0.25 / 24.0))}


def known_transits(targets, runs, dbe, out: Path):
    rows = []
    for t in [t for t in targets if t["role"] == "known_exop"]:
        night, ra, dec = t["night"], float(t["ra"]), float(t["dec"])
        lit_tc, lit_t14 = float(t["lit_tc"]), float(t["lit_t14_h"])
        for source in ("prod_db", "ref", "c90"):
            run = runs.get((night, "ref" if source == "prod_db" else source))
            if run is None:
                continue
            sid = run.star_at(ra, dec)
            base = {"night": night, "name": t["name"], "source": source, "star_id": sid, "lit_tc": lit_tc,
                    "lit_t14_h": lit_t14, "lit_depth": t.get("lit_depth", "")}
            if sid is not None:
                base.update(lit_counts(run, sid, lit_tc, lit_t14))
                r = run.sm[run.sm["star_id"] == sid].iloc[0]
                if source != "prod_db":
                    base.update({"search_detected": bool(r["transit_candidate"]), "search_snr": r["transit_snr"],
                                 "search_tier": r["transit_tier"], "search_flags": r["transit_flags_str"],
                                 "search_depth": r["transit_depth"], "search_tc": r["transit_tc_bjd_tdb"],
                                 "search_duration_h": r["transit_duration_hours"], "search_n_in": r["transit_n_in"],
                                 "r90_pass": r["transit_r90_pass"]})
            key = {"prod_db": "prod", "ref": "ref", "c90": "c90"}[source]
            ev = dbe.get((night, key))
            sel = pd.DataFrame()
            if ev is not None and not ev.empty:
                sep = np.hypot((ev["ra"] - ra) * math.cos(math.radians(dec)), ev["dec"] - dec) * 3600.0
                sel = ev[sep <= 2.5]
            if sel.empty:
                rows.append(base)
            for _, e in sel.iterrows():
                row = dict(base)
                row.update({"det_id": e["det_id"], "origin": e["origin"], "status": e["status"],
                            "auto_status": e["auto_status"], "auto_reason_classes": e["reason_classes"],
                            "superseded_by": e["superseded_by"], "db_snr": e["snr"], "db_tier": e["tier"],
                            "db_flags": e["flags"], "fit_tc": e["fit_tc"], "fit_tc_err": e["tc_err"],
                            "fit_depth": e["fit_depth"], "fit_depth_err": e["depth_err"], "fit_t14_h": e["t14_h"],
                            "fit_t14_err": e["t14_err"], "ingress_frac": e["ingress_frac"],
                            "converged": e["converged"], "t14_lower_limit": e["t14_lower_limit"],
                            "incomplete_reason": e["incomplete_reason"]})
                if pd.notna(e["fit_tc"]):
                    row["fit_tc_minus_lit_min"] = (e["fit_tc"] - lit_tc) * 1440.0
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "known_transits.csv", index=False)
    print(f"known_transits.csv: {len(rows)} rows")


# ------------------------------------------------------------------ item 2
def binned_rms(run: RunData, tmin: float, minutes=30.0, min_bins=5) -> pd.Series:
    """rms (MAD) of the 30-min bin means of every star's light curve (bins with >= half the expected points)."""
    d = run.lcs
    y = d["lc"] / d.groupby("star_id")["lc"].transform("median")
    k = np.floor((d["bjd_tdb"] - tmin) / (minutes / 1440.0)).astype(int)
    g = pd.DataFrame({"s": d["star_id"].to_numpy(), "k": k.to_numpy(), "y": y.to_numpy()}).groupby(["s", "k"])["y"]
    agg = g.agg(["mean", "count"]).reset_index()
    need = 0.5 * minutes * 60.0 / run.cadence_s
    agg = agg[agg["count"] >= need]
    return agg.groupby("s")["mean"].apply(lambda v: mad_sigma(v.to_numpy()) if len(v) >= min_bins else np.nan)


def precision(night, ref: RunData, c90: RunData, out: Path, summary_rows: list):
    tmin = float(ref.lcs["bjd_tdb"].min())
    b_ref, b_c90 = binned_rms(ref, tmin), binned_rms(c90, tmin)
    a = ref.stars.set_index("star_id")
    b = c90.stars.set_index("star_id")
    same = np.allclose(a["ra"].to_numpy(), b["ra"].reindex(a.index).to_numpy(), equal_nan=True)
    if not same:
        print(f"WARNING: night {night}: star sets differ between ref and c90")
    t = pd.DataFrame({"star_id": a.index, "ra": a["ra"].to_numpy(), "dec": a["dec"].to_numpy(), "mag": a["mag"].to_numpy(),
                      "n_epochs_ref": a["n_epochs"].to_numpy(), "n_epochs_c90": b["n_epochs"].reindex(a.index).to_numpy(),
                      "rms_ref": a["rms"].to_numpy(), "rms_c90": b["rms"].reindex(a.index).to_numpy(),
                      "expected_ref": a["expected_noise"].to_numpy(),
                      "expected_c90": b["expected_noise"].reindex(a.index).to_numpy(),
                      "err_scale_ref": a["err_scale"].to_numpy(), "err_scale_c90": b["err_scale"].reindex(a.index).to_numpy(),
                      "is_comparison_ref": a["is_comparison"].to_numpy(),
                      "rms30_ref": b_ref.reindex(a.index).to_numpy(), "rms30_c90": b_c90.reindex(a.index).to_numpy()})
    t["rms_ratio"] = t["rms_c90"] / t["rms_ref"]
    t["rms30_ratio"] = t["rms30_c90"] / t["rms30_ref"]
    t.to_csv(out / f"precision_{night}_stars.csv", index=False)
    good = t[(t["n_epochs_ref"] >= 0.5 * ref.n_frames) & (t["n_epochs_c90"] >= 0.5 * c90.n_frames)]
    lo = math.floor(good["mag"].min()) if len(good) else 0
    bins = [(m, m + 1) for m in range(int(lo), int(math.ceil(good["mag"].max())) if len(good) else 0)]
    sel = [(f"{m0}..{m1}", good[(good["mag"] >= m0) & (good["mag"] < m1)]) for m0, m1 in bins]
    comp = good[good["is_comparison_ref"].astype(bool)]
    if len(comp):
        m0 = float(np.nanpercentile(comp["mag"], 2))
        sel.append(("brightest 1 mag of comparison stars", comp[(comp["mag"] >= m0) & (comp["mag"] < m0 + 1)]))
    for label, g in sel:
        if len(g) < 3:
            continue
        summary_rows.append({
            "night": night, "mag_bin": label, "n_stars": len(g), "median_rms_ref": g["rms_ref"].median(),
            "median_rms_c90": g["rms_c90"].median(), "median_rms_ratio": g["rms_ratio"].median(),
            "white_noise_expectation_rms_ratio": 1.0 / math.sqrt(3.0),
            "median_expected_ratio": (g["expected_c90"] / g["expected_ref"]).median(),
            "median_err_scale_ref": g["err_scale_ref"].median(), "median_err_scale_c90": g["err_scale_c90"].median(),
            "median_rms30_ref": g["rms30_ref"].median(), "median_rms30_c90": g["rms30_c90"].median(),
            "median_rms30_ratio": g["rms30_ratio"].median(),
            "white_noise_expectation_rms30_ratio": math.sqrt(4.0 / 3.0)})


# ------------------------------------------------------------------ item 3
def detections(night, ref: RunData, c90: RunData, dbe, out: Path):
    rows = {}
    for name, a, b in (("ref", ref, c90), ("c90", c90, ref)):
        cand = a.candidates().reset_index(drop=True)
        m = match_runs(a, b)
        d = pd.concat([cand[["star_id", "ra", "dec", "mag", "transit_snr", "transit_depth", "transit_tc_bjd_tdb",
                             "transit_duration_hours", "transit_tier", "transit_flags_str", "transit_r90_pass",
                             "gaia_id"]], m.drop(columns=["star_id"])], axis=1) if len(cand) else cand
        evs = dbe.get((night, name))
        ex = []
        for _, r in d.iterrows():
            e = db_match(evs, float(r["ra"]), float(r["dec"]), float(r["transit_tc_bjd_tdb"]), float(r["transit_duration_hours"]))
            ex.append({"db_det_id": e["det_id"] if e is not None else np.nan,
                       "db_status": e["status"] if e is not None else "", "db_auto_status": (e["auto_status"] if e is not None else "") or "",
                       "db_auto_classes": e["reason_classes"] if e is not None else ""})
        d = pd.concat([d.reset_index(drop=True), pd.DataFrame(ex)], axis=1) if len(d) else d
        d.to_csv(out / f"detections_{night}_{name}.csv", index=False)
        rows[name] = d
    r, c = rows["ref"], rows["c90"]
    return {"night": night, "n_candidates_ref": len(r), "n_candidates_c90": len(c),
            "ref_also_in_c90": int(r["matched"].sum()) if len(r) else 0, "ref_vanished_in_c90": int((~r["matched"]).sum()) if len(r) else 0,
            "c90_also_in_ref": int(c["matched"].sum()) if len(c) else 0, "c90_new_without_ref": int((~c["matched"]).sum()) if len(c) else 0,
            "ref_db_auto_rejected": int((r.get("db_auto_status", pd.Series(dtype=str)) == "REJECTED").sum()) if len(r) else 0,
            "c90_db_auto_rejected": int((c.get("db_auto_status", pd.Series(dtype=str)) == "REJECTED").sum()) if len(c) else 0}


def reject_counts(night, dbe) -> list[dict]:
    rows = []
    for source, key in (("prod_db", "prod"), ("ref_db", "ref"), ("c90_db", "c90")):
        e = dbe.get((night, key))
        if e is None or e.empty:
            continue
        s = e[(e["origin"] == "search") & e["superseded_by"].isna()]
        rej = s[(s["status"] == "UNCONFIRMED") & (s["auto_status"] == "REJECTED")]
        row = {"night": night, "source": source, "n_search_events": len(s), "n_auto_rejected": len(rej),
               "auto_reject_fraction": len(rej) / len(s) if len(s) else np.nan,
               "n_person_rejected": int((s["status"] == "REJECTED").sum()), "n_confirmed": int((s["status"] == "CONFIRMED").sum()),
               "n_open": int(((s["status"] == "UNCONFIRMED") & (s["auto_status"] != "REJECTED")).sum())}
        for c in CLASSES + ["OTHER"]:
            row[c] = int(sum(c in str(x).split(";") for x in rej["reason_classes"]))
        rows.append(row)
    return rows


def person_fate(night, runs, dbe, out_rows: list):
    prod = dbe.get((night, "prod"))
    ref, c90 = runs[(night, "ref")], runs[(night, "c90")]
    if prod is None or prod.empty:
        return
    lab = prod[(prod["origin"] == "search") & (prod["status"].isin(["REJECTED", "CONFIRMED"]))]
    rc, cc_ = ref.candidates(), c90.candidates()

    def found(run, cand, r):
        sid = run.star_at(float(r["ra"]), float(r["dec"]))
        if sid is None:
            return None
        x = cand[cand["star_id"] == sid]
        if x.empty:
            return None
        x = x.iloc[0]
        if abs(float(x["transit_tc_bjd_tdb"]) - float(r["tc_bjd_tdb"])) < float(r["duration_h"]) / 48.0:
            return x
        return None

    for _, r in lab.iterrows():
        a, b = found(ref, rc, r), found(c90, cc_, r)
        e = db_match(dbe.get((night, "c90")), float(r["ra"]), float(r["dec"]), float(r["tc_bjd_tdb"]), float(r["duration_h"]))
        out_rows.append({"night": night, "prod_det_id": r["det_id"], "prod_obj_id": r["obj_id"], "gaia_id": r["gaia_id"],
                         "ra": r["ra"], "dec": r["dec"], "prod_status": r["status"], "prod_snr": r["snr"],
                         "prod_tc": r["tc_bjd_tdb"], "prod_duration_h": r["duration_h"], "prod_depth": r["depth"],
                         "in_ref": a is not None, "ref_snr": float(a["transit_snr"]) if a is not None else np.nan,
                         "in_c90": b is not None, "c90_snr": float(b["transit_snr"]) if b is not None else np.nan,
                         "c90_depth": float(b["transit_depth"]) if b is not None else np.nan,
                         "c90_db_status": e["status"] if e is not None else "",
                         "c90_db_auto_status": (e["auto_status"] if e is not None else "") or "",
                         "c90_db_auto_classes": e["reason_classes"] if e is not None else ""})


# ------------------------------------------------------------------ item 4
def night_summary(conn, source, telescope, label) -> tuple[dict, pd.DataFrame]:
    with conn.cursor() as cur:
        cur.execute("SELECT night_id, n_frames, n_kept, noise_cut->>'n_stars', noise_cut->>'n_stored' FROM relphot.night "
                    "WHERE label = %s AND telescope = %s", (label, telescope))
        nid, nf, nk, nst, nsto = cur.fetchone()
        cur.execute("SELECT bjd_tdb FROM relphot.frame WHERE night_id = %s AND kept AND bjd_tdb IS NOT NULL ORDER BY bjd_tdb", (nid,))
        t = np.array([r[0] for r in cur.fetchall()], float)
        cur.execute(
            "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY sn.rms), percentile_cont(0.5) WITHIN GROUP "
            "(ORDER BY sn.rms / NULLIF(sn.expected_noise, 0)) FROM relphot.star_night sn, (SELECT percentile_cont(0.02) "
            "WITHIN GROUP (ORDER BY mag) AS m0 FROM relphot.star_night WHERE night_id = %s AND is_comparison AND n_epochs >= %s) q "
            "WHERE sn.night_id = %s AND sn.is_comparison AND sn.n_epochs >= %s AND sn.mag BETWEEN q.m0 AND q.m0 + 1",
            (nid, 0.5 * nk, nid, 0.5 * nk))
        floor, ratio = cur.fetchone()
        cur.execute(_EVENT_SQL.replace("n.label = %s AND n.telescope = %s", "d.night_id = %s AND true"), (nid,))
        ev = num(cur_df(cur))
    ev = ev[(ev["origin"] == "search") & ev["superseded_by"].isna()] if len(ev) else ev
    span_h = float((t.max() - t.min()) * 24.0) if t.size > 1 else float("nan")
    n_stars = float(nst) if nst else float("nan")
    rej = ev[(ev["status"] == "UNCONFIRMED") & (ev["auto_status"] == "REJECTED")] if len(ev) else ev
    row = {"source": source, "telescope": telescope, "label": label, "n_frames": nf, "n_kept": nk, "span_h": span_h,
           "cadence_s": float(np.median(np.diff(t))) * 86400.0 if t.size > 2 else np.nan, "n_stars_searched": nst,
           "n_stored": nsto, "bright_floor_rms": floor, "bright_rms_over_expected": ratio, "n_transit_events": len(ev),
           "events_per_1000_stars_per_hour": len(ev) / (n_stars / 1000.0) / span_h if n_stars and span_h else np.nan,
           "n_auto_rejected": len(rej), "auto_reject_fraction": len(rej) / len(ev) if len(ev) else np.nan,
           "n_person_rejected": int((ev["status"] == "REJECTED").sum()) if len(ev) else 0,
           "n_open": int(((ev["status"] == "UNCONFIRMED") & (ev["auto_status"] != "REJECTED")).sum()) if len(ev) else 0,
           "n_tier1": int((ev["tier"] == 1).sum()) if len(ev) else 0,
           "n_duration_lt_0.6h": int((ev["duration_h"] < 0.6).sum()) if len(ev) else 0,
           "min_duration_h_snr7": float(ev.loc[ev["snr"] >= 7, "duration_h"].min()) if len(ev) and (ev["snr"] >= 7).any() else np.nan}
    for c in CLASSES + ["OTHER"]:
        row[c] = int(sum(c in reason_classes(x) for x in rej["auto_reason"])) if len(rej) else 0
    return row, ev


def shortest_t14(source, label, ev: pd.DataFrame) -> list[dict]:
    rows = []
    edges = [0.0, 0.005, 0.01, 0.02, 0.05, 10.0]
    if ev is None or ev.empty:
        return rows
    e = ev[ev["snr"] >= 7]
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = e[(e["depth"] >= lo) & (e["depth"] < hi)]
        rows.append({"source": source, "label": label, "depth_lo": lo, "depth_hi": hi, "n_events_snr7": len(g),
                     "min_duration_h": g["duration_h"].min() if len(g) else np.nan,
                     "median_duration_h": g["duration_h"].median() if len(g) else np.nan})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(cc.ROOT))
    ap.add_argument("--out", default=None, help="default <root>/metrics")
    ap.add_argument("--targets", default=str(Path(__file__).resolve().parent / "targets.csv"))
    ap.add_argument("--left-dir", default="{root}/{night}/ref/relphot")
    ap.add_argument("--right-dir", default="{root}/{night}/c90/relphot")
    ap.add_argument("--left-suffix", default="")
    ap.add_argument("--right-suffix", default="_c90")
    ap.add_argument("--left-dsn", default="auto", help="'auto' (relphot_cadence_ref), 'prod' (READ-ONLY), 'none' or a DSN")
    ap.add_argument("--right-dsn", default="auto", help="'auto' (relphot_cadence_c90), 'prod' (READ-ONLY), 'none' or a DSN")
    ap.add_argument("--skip-t80s", action="store_true", help="skip the T80S benchmark (item 4)")
    args = ap.parse_args()
    root = Path(args.root)
    out = cc.assert_safe_out(args.out or root / "metrics")
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)

    def conn_for(spec, which):
        if spec == "none":
            return None
        dsn = cc.prod_dsn() if spec == "prod" else (cc.scratch_dsn(which) if spec == "auto" else spec)
        try:
            return cc.ro_connect(dsn)
        except Exception as exc:
            print(f"WARNING: no database for {which} ({exc})")
            return None

    prod = cc.ro_connect(cc.prod_dsn())
    lconn, rconn = conn_for(args.left_dsn, "ref"), conn_for(args.right_dsn, "c90")
    with open(args.targets, newline="") as fh:
        targets = list(csv.DictReader(fh))

    runs, dbe = {}, {}
    for night in cc.NIGHTS:
        stem = cc.STEMS[night]
        runs[(night, "ref")] = RunData("ref", Path(args.left_dir.format(root=root, night=night)), stem + args.left_suffix, night)
        runs[(night, "c90")] = RunData("c90", Path(args.right_dir.format(root=root, night=night)), stem + args.right_suffix, night)
        dbe[(night, "prod")] = db_events(prod, night)
        dbe[(night, "ref")] = db_events(lconn, night)
        dbe[(night, "c90")] = db_events(rconn, night)

    known_transits(targets, runs, dbe, out)
    summary_rows, det_rows, rej_rows, fate_rows = [], [], [], []
    for night in cc.NIGHTS:
        precision(night, runs[(night, "ref")], runs[(night, "c90")], out, summary_rows)
        det_rows.append(detections(night, runs[(night, "ref")], runs[(night, "c90")], dbe, out))
        rej_rows += reject_counts(night, dbe)
        person_fate(night, runs, dbe, fate_rows)
    pd.DataFrame(summary_rows).to_csv(out / "precision_summary.csv", index=False)
    pd.DataFrame(det_rows).to_csv(out / "detections_summary.csv", index=False)
    pd.DataFrame(rej_rows).to_csv(out / "auto_reject_counts.csv", index=False)
    fate = pd.DataFrame(fate_rows)
    fate.to_csv(out / "person_rejected_fate.csv", index=False)
    if len(fate):
        summ = []
        for night, g in fate.groupby("night"):
            rj = g[g["prod_status"] == "REJECTED"]
            summ.append({"night": night, "n_person_rejected": len(rj), "survive_in_ref": int(rj["in_ref"].sum()),
                         "survive_in_c90": int(rj["in_c90"].sum()),
                         "vanish_in_c90": int((~rj["in_c90"]).sum()),
                         "c90_survivors_auto_rejected": int(((rj["c90_db_auto_status"] == "REJECTED") & rj["in_c90"]).sum()),
                         "c90_new_events_without_ref": next((d["c90_new_without_ref"] for d in det_rows if d["night"] == night), np.nan),
                         "n_confirmed": int((g["prod_status"] == "CONFIRMED").sum()),
                         "confirmed_in_c90": int(g[g["prod_status"] == "CONFIRMED"]["in_c90"].sum())})
        pd.DataFrame(summ).to_csv(out / "person_rejected_fate_summary.csv", index=False)
    print(f"item 1-3 CSVs in {out}")

    bench, t14 = [], []
    for night in cc.NIGHTS:
        for source, conn in (("prod_db", prod), ("ref_db", lconn), ("c90_db", rconn)):
            if conn is None:
                continue
            try:
                row, ev = night_summary(conn, source, "ROBO43", night)
            except Exception as exc:  # night not in this database
                print(f"WARNING: benchmark {source} {night}: {exc}")
                conn.rollback()
                continue
            bench.append(row)
            t14 += shortest_t14(source, night, ev)
    if not args.skip_t80s:
        with prod.cursor() as cur:
            cur.execute("SELECT label FROM relphot.night WHERE telescope = 'T80S' AND object = 'MC0087' ORDER BY night_date")
            labels = [r[0] for r in cur.fetchall()]
        for lab in labels:
            row, ev = night_summary(prod, "prod_db", "T80S", lab)
            bench.append(row)
            t14 += shortest_t14("prod_db T80S", lab, ev)
    pd.DataFrame(bench).to_csv(out / "benchmark_nights.csv", index=False)
    pd.DataFrame(t14).to_csv(out / "benchmark_shortest_t14.csv", index=False)
    print(f"benchmark_nights.csv: {len(bench)} nights; all metrics written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
