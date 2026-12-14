"""Tests for the raw-data inventory (relphot.db.scan_raw / raw_status / raw_rules).

Needs RELPHOT_TEST_DSN (see tests/test_db_schema.py's module docstring); the database tests are
skipped with an explicit reason without it. They build a small synthetic archive under
``tmp_path`` (``<root>/T80S/raw/<night>/*.fits.fz`` with the image header in HDU 1 and
``<root>/T80S/reduced/<night>`` with the pipeline's status files) and scan it into a throwaway
``relphot`` schema.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psycopg
import pytest
from astropy.io import fits

from relphot.db.connect import resolve_dsn
from relphot.db.raw_profiles import default_archives, read_header
from relphot.db.raw_rules import add_rule, load_rules, remove_rule
from relphot.db.raw_status import Rule
from relphot.db.scan_raw import (
    dry_run_scan,
    link_frames_to_raw,
    recompute_status,
    renormalise,
    scan_raw,
)
from relphot.db.schema import init_schema
from relphot.exceptions import ConfigError, RelphotError

STEPS = ["overscan", "trim", "bias", "dark", "flat", "mask", "cosmics", "gain", "weight"]


@pytest.fixture
def test_conn():
    try:
        dsn = resolve_dsn(env_var="RELPHOT_TEST_DSN")
    except ConfigError as exc:
        pytest.skip(f"no RELPHOT_TEST_DSN available: {exc}")
    conn = psycopg.connect(dsn)
    with conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS relphot CASCADE")
    conn.commit()
    init_schema(conn)
    yield conn
    conn.close()


def _write_raw(path: Path, **cards) -> None:
    """A tiny T80S-style file: empty primary HDU, the header in HDU 1."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = fits.ImageHDU(np.zeros((2, 2), dtype=np.int16))
    for key, value in cards.items():
        ext.header[key.replace("_", "-")] = value
    fits.HDUList([fits.PrimaryHDU(), ext]).writeto(path, overwrite=True)


def _science(root: Path, night: str, name: str, obj: str, date_obs: str) -> str:
    _write_raw(
        root / "T80S" / "raw" / night / f"{name}.fits.fz",
        IMAGETYP="OBJECT", OBJECT=obj, FILTER="R", EXPTIME=90.0, DATE_OBS=date_obs,
        RA="05:18:08.455", DEC="-70:58:01.952", AIRMASS=1.5, INSTRUME="T80Cam",
    )
    return name


def _bias(root: Path, night: str, name: str) -> str:
    _write_raw(
        root / "T80S" / "raw" / night / f"{name}.fits.fz",
        IMAGETYP="ZERO", FILTER="R", EXPTIME=0.0, DATE_OBS="2025-12-05T10:05:49.420000",
    )
    return name


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _proc_row(night: str, stem: str, *, code: int = 3, status: str = "reduced_degraded",
              applied: list[str] | None = None, skipped: list[str] | None = None,
              error: str = "") -> dict:
    return {
        "path": f"/ssdsto1/data/T80S/{night}/{stem}.fits.fz", "raw_name": f"{stem}.fits.fz",
        "proc_code": code, "proc_status": status,
        "steps_applied": ";".join(applied if applied is not None else STEPS),
        "steps_skipped": ";".join(skipped if skipped is not None else ["dark"]),
        "error": error,
        "product_path": f"/ssdsto1/data/T80S_reduced/{night}/{stem}_proc.fits",
        "wcs_solved": False, "astrom_rms_arcsec": "", "fwhm_arcsec": "", "zeropoint": "",
        "is_photometric": "", "duration_s": 54.0,
    }


def _astrom_row(night: str, stem: str, *, solved: bool, rms: float, error: str = "") -> dict:
    return {
        "path": f"/ssdsto1/data/T80S_reduced/{night}/{stem}_proc.fits",
        "raw_name": f"{stem}_proc.fits", "output_path": "", "solved": solved, "rms_arcsec": rms,
        "error": error,
    }


def _reduced_night(root: Path, night: str, proc: list[dict], astrom: list[dict] | None = None,
                   catalogued: list[str] | None = None, products: list[str] | None = None,
                   inputs: list[str] | None = None) -> Path:
    """A reduced night directory as the robo43 pipeline leaves it."""
    red = root / "T80S" / "reduced" / night
    red.mkdir(parents=True, exist_ok=True)
    if proc:
        _csv(red / "proc_status.csv", proc)
    if astrom:
        _csv(red / "astrometry_status.csv", astrom)
    with (red / "change_log.jsonl").open("w") as handle:
        handle.write(json.dumps({"steps": [{"step": s, "applied": True} for s in STEPS]}) + "\n")
    for stem in products if products is not None else [r["raw_name"].split(".")[0] for r in proc]:
        (red / f"{stem}_proc.fits").write_text("x")
    for stem in catalogued or []:
        (red / "psf").mkdir(exist_ok=True)
        (red / "psf" / f"{stem}_proc_forced_catalog.csv").write_text("x")
    if inputs:
        (red / "inputs_all.txt").write_text("\n".join(inputs) + "\n")
    return red


@pytest.fixture
def archive(tmp_path) -> Path:
    """T80S raw nights 20251202 (MC0092 only), 20251204 (mixed MC0087/MC0092, reduced),
    20260110 (UNUSABLE marker), 20260119 (two blocks, only the second reduced)."""
    root = tmp_path
    # 20251202: MC0092 only, never processed
    for i in range(3):
        _science(root, "20251202", f"TOO-20251203-02{i}000", "MC0092", f"2025-12-03T02:{i}0:00")
    _bias(root, "20251202", "bias-20251203-100000")

    # 20251204: 5 MC0087 frames (ok, ok, astrometry-rejected, fails at flat, fails to read),
    # 2 MC0092
    night = "20251204"
    stems = [
        _science(root, night, f"TOO-20251205-01{i}000", "MC0087", f"2025-12-05T01:{i}0:00")
        for i in range(5)
    ]
    for i in range(2):
        _science(root, night, f"TOO-20251205-03{i}000", "MC0092", f"2025-12-05T03:{i}0:00")
    _bias(root, night, "bias-20251205-100612")
    proc = [_proc_row(night, s) for s in stems[:3]]
    proc.append(_proc_row(night, stems[3], code=4, status="reduction_error",
                          applied=["overscan", "trim", "bias"], skipped=["dark"],
                          error="flat division failed"))
    proc.append(_proc_row(night, stems[4], code=4, status="reduction_error", applied=[],
                          skipped=[], error="failed to read raw frame: truncated"))
    astrom = [
        _astrom_row(night, stems[0], solved=True, rms=0.31),
        _astrom_row(night, stems[1], solved=True, rms=0.42),
        _astrom_row(night, stems[2], solved=False, rms=0.521,
                    error='residual rms 0.521" exceeds rms_max_arcsec=0.5'),
    ]
    _reduced_night(
        root, night, proc, astrom, catalogued=stems[:2], products=stems[:3],
        inputs=["/ssdsto1/data/T80S/20251202/bias-20251203-100000.fits.fz"],
    )
    (root / "T80S" / "reduced" / night / "integrity_check.txt").write_text(
        "".join(f"{s}.fits.fz OK ('OBJECT', 'MC0087')\n" for s in stems) + "NBAD 0 of 5\n"
    )

    # 20260110: unusable night with a marker
    for i in range(2):
        _science(root, "20260110", f"TOO-20260111-06{i}000", "MC0087", f"2026-01-11T06:{i}0:00")
    _bias(root, "20260110", "bias-20260111-100000")
    red = root / "T80S" / "reduced" / "20260110"
    red.mkdir(parents=True)
    (red / "UNUSABLE.txt").write_text(
        "T80S 20260110 (MC0087) -- UNUSABLE, not processed.\nSecond line.\n"
    )

    # 20260119: block 1 (02:09-02:34 UT, skipped) and block 2 (06:xx, processed)
    block1 = [
        _science(root, "20260119", f"TOO-20260120-02{i}000", "MC0087",
                 f"2026-01-20T02:{9 + i:02d}:00")
        for i in range(3)
    ]
    block2 = [
        _science(root, "20260119", f"TOO-20260120-06{i}000", "MC0087", f"2026-01-20T06:{i}0:00")
        for i in range(2)
    ]
    _reduced_night(
        root, "20260119", [_proc_row("20260119", s) for s in block2],
        [_astrom_row("20260119", s, solved=True, rms=0.3) for s in block2], catalogued=block2,
    )
    assert len(block1) == 3
    return root


def _statuses(conn, night: str, where: str = "TRUE") -> dict[str, tuple[str, str | None]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT stem, status, status_reason FROM relphot.raw_frame "
            f"WHERE night_label = %s AND {where}",
            (night,),
        )
        return {stem: (status, reason) for stem, status, reason in cur.fetchall()}


def _scan(conn, root: Path, **kwargs):
    return scan_raw(conn, list(default_archives(root).values()), workers=2, **kwargs)


def test_scan_fills_physical_columns_and_headers(test_conn, archive) -> None:
    report = _scan(test_conn, archive)
    assert {n.night_label: n.n_files for n in report.nights} == {
        "20251202": 4, "20251204": 8, "20260110": 3, "20260119": 5,
    }
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT telescope, instrument, frame_type, object, filter, exptime, date_obs, mjd, "
            "ra_deg, dec_deg, size_bytes, header_ok FROM relphot.raw_frame "
            "WHERE stem = 'TOO-20251205-010000'"
        )
        row = cur.fetchone()
        cur.execute(
            "SELECT h.header ->> 'OBJECT' FROM relphot.raw_header h JOIN relphot.raw_frame r "
            "USING (raw_id) WHERE r.stem = 'TOO-20251205-010000'"
        )
        (obj,) = cur.fetchone()
    assert row[:6] == ("T80S", "T80Cam", "science", "MC0087", "R", 90.0)
    assert row[6] == datetime(2025, 12, 5, 1, 0, tzinfo=UTC)
    assert row[7] == pytest.approx(61014.0416667, abs=1e-6)
    assert row[8] == pytest.approx(79.5352, abs=1e-4)
    assert row[9] == pytest.approx(-70.9672, abs=1e-4)
    assert row[10] > 0 and row[11] is True
    assert obj == "MC0087"


def test_mixed_night_field_rule_excludes_only_the_mc0092_frames(test_conn, archive) -> None:
    _scan(test_conn, archive)
    before = _statuses(test_conn, "20251204")
    assert before["TOO-20251205-030000"] == ("not_processed", "not_in_pipeline_inputs")
    assert before["TOO-20251205-031000"] == ("not_processed", "not_in_pipeline_inputs")
    assert before["bias-20251205-100612"][0] == "calibration"
    assert _statuses(test_conn, "20251202", "frame_type = 'science'") == {
        f"TOO-20251203-02{i}000": ("not_processed", "not_yet_processed") for i in range(3)
    }

    rule_id = add_rule(
        test_conn,
        Rule(rule_id=None, archive="T80S", object="MC0092", reason="field_unusable",
             note="too sparse for long-term variability"),
    )
    assert recompute_status(test_conn, "T80S") > 0

    after = _statuses(test_conn, "20251204")
    for stem in ("TOO-20251205-030000", "TOO-20251205-031000"):
        assert after[stem] == ("excluded", "field_unusable")
    # every MC0087 frame and the bias keep the status they had
    for stem, value in before.items():
        if not stem.startswith("TOO-20251205-03"):
            assert after[stem] == value
    with test_conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM relphot.raw_frame WHERE rule_id = %s", (rule_id,))
        # 2 frames of 20251204 + 3 of 20251202; bias frames are never covered
        assert cur.fetchone() == (5,)
    assert _statuses(test_conn, "20251202", "frame_type = 'science'") == {
        f"TOO-20251203-02{i}000": ("excluded", "field_unusable") for i in range(3)
    }

    assert remove_rule(test_conn, rule_id)
    recompute_status(test_conn)
    assert _statuses(test_conn, "20251204") == before


def test_two_block_night_with_a_before_rule(test_conn, archive) -> None:
    _scan(test_conn, archive)
    assert {s for s, _ in _statuses(test_conn, "20260119", "frame_type = 'science'").values()} == {
        "not_processed", "reduced"
    }
    add_rule(
        test_conn,
        Rule(rule_id=None, archive="T80S", night_label="20260119", frame_type="science",
             date_obs_to=datetime(2026, 1, 20, 3, tzinfo=UTC), reason="block_skipped",
             note="first block skipped by user"),
    )
    recompute_status(test_conn, "T80S")
    result = _statuses(test_conn, "20260119", "frame_type = 'science'")
    block1 = {s: v for s, v in result.items() if s.startswith("TOO-20260120-02")}
    block2 = {s: v for s, v in result.items() if s.startswith("TOO-20260120-06")}
    assert len(block1) == 3 and set(block1.values()) == {("excluded", "block_skipped")}
    assert len(block2) == 2 and set(block2.values()) == {("reduced", "not_loaded_in_relphot")}


def test_unusable_marker_becomes_a_marker_rule(test_conn, archive) -> None:
    _scan(test_conn, archive)
    rules = [r for r in load_rules(test_conn) if r.source == "marker"]
    assert [(r.archive, r.night_label, r.reason, r.frame_type) for r in rules] == [
        ("T80S", "20260110", "night_unusable", "science")
    ]
    assert rules[0].note == "T80S 20260110 (MC0087) -- UNUSABLE, not processed."
    result = _statuses(test_conn, "20260110")
    assert result["TOO-20260111-060000"] == ("excluded", "night_unusable")
    assert result["TOO-20260111-061000"] == ("excluded", "night_unusable")
    assert result["bias-20260111-100000"][0] == "calibration"  # the night's bias still serves

    # the marker is removed: a forced rescan drops the rule and the frames fall back
    (archive / "T80S" / "reduced" / "20260110" / "UNUSABLE.txt").unlink()
    _scan(test_conn, archive)
    assert [r for r in load_rules(test_conn) if r.source == "marker"] == []
    assert _statuses(test_conn, "20260110")["TOO-20260111-060000"] == (
        "not_processed", "not_in_pipeline_inputs"
    )


def test_reduce_failure_records_stage_and_step(test_conn, archive) -> None:
    _scan(test_conn, archive)
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT proc_state, fail_stage, fail_step, fail_message, steps_applied, steps_skipped, "
            "status, status_reason FROM relphot.raw_frame WHERE stem = %s",
            ("TOO-20251205-013000",),
        )
        flat = cur.fetchone()
        cur.execute(
            "SELECT fail_stage, fail_step, fail_message, status, status_reason "
            "FROM relphot.raw_frame WHERE stem = %s",
            ("TOO-20251205-014000",),
        )
        read = cur.fetchone()
    assert flat == (
        "reduce_failed", "reduce", "flat", "flat division failed",
        ["overscan", "trim", "bias"], ["dark"], "failed_reduction", "flat",
    )
    assert read[:2] == ("reduce", "read") and "failed to read raw frame" in read[2]
    assert read[3:] == ("failed_reduction", "read")


def test_astrometry_rms_rejection(test_conn, archive) -> None:
    _scan(test_conn, archive)
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT astrom_state, astrom_rms_arcsec, fail_stage, status, status_reason, phot_state "
            "FROM relphot.raw_frame WHERE stem = %s",
            ("TOO-20251205-012000",),
        )
        rejected = cur.fetchone()
        cur.execute(
            "SELECT astrom_state, astrom_rms_arcsec, phot_state, forced_catalog_path "
            "FROM relphot.raw_frame WHERE stem = %s",
            ("TOO-20251205-010000",),
        )
        solved = cur.fetchone()
    assert rejected[0] == "rejected_rms" and rejected[1] == pytest.approx(0.521)
    assert rejected[2:5] == ("astrometry", "dropped_astrometry", "astrometry_rms")
    assert solved[:3] == ("solved", pytest.approx(0.31), "psf_ok")
    assert solved[3].endswith(
        "/T80S/reduced/20251204/psf/TOO-20251205-010000_proc_forced_catalog.csv"
    )


def test_integrity_and_calibration_inputs(test_conn, archive) -> None:
    _scan(test_conn, archive)
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT integrity_state FROM relphot.raw_frame WHERE stem = 'TOO-20251205-010000'"
        )
        assert cur.fetchone() == ("ok",)
        cur.execute(
            "SELECT calib_for, status_reason FROM relphot.raw_frame "
            "WHERE stem = 'bias-20251203-100000'"
        )
        # used by the 20251204 reduction; its own night has science frames
        assert cur.fetchone() == (["20251204"], None)
    (archive / "T80S" / "raw" / "20251204" / "TOO-20251205-010000.fits.fz").write_bytes(b"junk")
    _scan(test_conn, archive)
    # the pipeline evidence of the frame wins over its (now) unreadable header
    assert _statuses(test_conn, "20251204")["TOO-20251205-010000"][0] == "reduced"


def test_unreadable_header_and_ignored_files(test_conn, archive) -> None:
    raw = archive / "T80S" / "raw" / "20251202"
    (raw / "TOO-20251203-029999.fits.fz").write_text("not fits")
    (raw / "notes.txt").write_text("x")
    (raw / "preview.png").write_text("x")
    _scan(test_conn, archive)
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT header_ok, header_error, frame_type, status, status_reason "
            "FROM relphot.raw_frame WHERE stem = 'TOO-20251203-029999'"
        )
        row = cur.fetchone()
        cur.execute(
            "SELECT n_files, n_ignored FROM relphot.raw_scan_dir WHERE night_label = '20251202'"
        )
        counts = cur.fetchone()
    assert row[0] is False and "OSError" in row[1]
    assert row[3:] == ("unreadable", "header_unreadable")
    assert counts == (5, 2)


def test_link_pass_sets_frame_raw_id_and_relphot_state(test_conn, archive) -> None:
    _scan(test_conn, archive, link=False)
    with test_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.night "
            "(telescope, night_date, label, n_frames, n_kept, source_dir) "
            "VALUES ('T80S', '2025-12-04', '20251204', 3, 1, '/x') RETURNING night_id"
        )
        (night_id,) = cur.fetchone()
        for index, (name, kept) in enumerate(
            [("TOO-20251205-010000_proc.fits", True), ("TOO-20251205-011000_proc.fits", False),
             ("TOO-20251205-099999_proc.fits", True)]
        ):
            cur.execute(
                "INSERT INTO relphot.frame (night_id, frame_index, file_name, kept) "
                "VALUES (%s, %s, %s, %s)", (night_id, index, name, kept),
            )
    test_conn.commit()

    report = link_frames_to_raw(test_conn)
    assert (report.linked, report.unlinked) == (2, 1)
    assert report.examples == ["20251204/TOO-20251205-099999_proc.fits"]
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT f.file_name, r.stem, r.relphot_state FROM relphot.frame f "
            "JOIN relphot.raw_frame r ON r.raw_id = f.raw_id ORDER BY f.frame_index"
        )
        assert cur.fetchall() == [
            ("TOO-20251205-010000_proc.fits", "TOO-20251205-010000", "kept"),
            ("TOO-20251205-011000_proc.fits", "TOO-20251205-011000", "dropped"),
        ]
    result = _statuses(test_conn, "20251204")
    assert result["TOO-20251205-010000"] == ("used", None)
    assert result["TOO-20251205-011000"] == ("dropped_relphot", "dropped")
    assert result["TOO-20251205-012000"][0] == "dropped_astrometry"

    # a relphot frame removed from the night: its raw frame is dropped by relphot, never "used"
    with test_conn.cursor() as cur:
        cur.execute("DELETE FROM relphot.frame WHERE file_name = 'TOO-20251205-011000_proc.fits'")
    test_conn.commit()
    link_frames_to_raw(test_conn, night_id)
    assert _statuses(test_conn, "20251204")["TOO-20251205-011000"] == (
        "dropped_relphot", "not_in_relphot_frames"
    )
    # idempotent
    again = link_frames_to_raw(test_conn)
    assert (again.linked, again.unlinked) == (1, 1)


def test_link_is_a_noop_without_the_inventory_tables(test_conn) -> None:
    with test_conn.cursor() as cur:
        cur.execute("DROP VIEW relphot.raw_night_summary")
        cur.execute("ALTER TABLE relphot.frame DROP COLUMN raw_id")
        cur.execute("DROP TABLE relphot.raw_header, relphot.raw_scan_dir, relphot.raw_frame")
    test_conn.commit()
    report = link_frames_to_raw(test_conn)
    assert (report.linked, report.unlinked) == (0, 0)


def test_incremental_rescan_does_not_reread_unchanged_files(test_conn, archive) -> None:
    calls: list[str] = []

    def counting_reader(path: Path) -> dict:
        calls.append(path.name)
        return read_header(path)

    first = _scan(test_conn, archive, reader=counting_reader)
    n_files = sum(n.n_files for n in first.nights)
    assert len(calls) == n_files == sum(n.n_read for n in first.nights)

    calls.clear()
    second = _scan(test_conn, archive, reader=counting_reader)
    assert calls == []
    assert all(n.n_new == 0 and n.n_changed == 0 and n.n_read == 0 for n in second.nights)
    assert not any(n.evidence_read for n in second.nights)

    # one file changes, one is new, one disappears
    raw = archive / "T80S" / "raw" / "20251204"
    changed = raw / "TOO-20251205-010000.fits.fz"
    _write_raw(changed, IMAGETYP="OBJECT", OBJECT="MC0087", FILTER="V", EXPTIME=60.0,
               DATE_OBS="2025-12-05T01:00:00", EXTRA="x" * 200)
    os.utime(changed, (changed.stat().st_atime, changed.stat().st_mtime + 5))
    _science(archive, "20251204", "TOO-20251205-050000", "MC0087", "2025-12-05T05:00:00")
    (raw / "bias-20251205-100612.fits.fz").unlink()
    calls.clear()
    third = _scan(test_conn, archive, reader=counting_reader)
    assert sorted(calls) == ["TOO-20251205-010000.fits.fz", "TOO-20251205-050000.fits.fz"]
    night = next(n for n in third.nights if n.night_label == "20251204")
    assert (night.n_new, night.n_changed, night.n_vanished) == (1, 1, 1)
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT filter, exptime FROM relphot.raw_frame WHERE stem = 'TOO-20251205-010000'"
        )
        assert cur.fetchone() == ("V", 60.0)
        cur.execute("SELECT present FROM relphot.raw_frame WHERE stem = 'bias-20251205-100612'")
        assert cur.fetchone() == (False,)

    calls.clear()
    _scan(test_conn, archive, reader=counting_reader, force=True)
    assert len(calls) == n_files  # +1 new -1 vanished


def test_rescan_keeps_manual_rules_and_statuses(test_conn, archive) -> None:
    _scan(test_conn, archive)
    add_rule(test_conn, Rule(rule_id=None, archive="T80S", object="MC0092",
                             reason="field_unusable", note="n"))
    recompute_status(test_conn)
    before = _statuses(test_conn, "20251204")
    _scan(test_conn, archive, force=True)
    assert _statuses(test_conn, "20251204") == before


def test_renormalise_rederives_core_columns_from_stored_headers(test_conn, archive) -> None:
    _scan(test_conn, archive)
    with test_conn.cursor() as cur:
        cur.execute("UPDATE relphot.raw_frame SET object = NULL, frame_type = 'unknown'")
    test_conn.commit()
    assert renormalise(test_conn, list(default_archives(archive).values())) > 0
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT object, frame_type FROM relphot.raw_frame WHERE stem = 'TOO-20251205-010000'"
        )
        assert cur.fetchone() == ("MC0087", "science")


def test_add_rule_validates_its_input(test_conn) -> None:
    with pytest.raises(RelphotError, match="restrict"):
        add_rule(test_conn, Rule(rule_id=None, archive="T80S", reason="other", note="n"))
    with pytest.raises(RelphotError, match="reason"):
        add_rule(test_conn, Rule(rule_id=None, archive="T80S", night_label="1", reason="bad",
                                 note="n"))
    with pytest.raises(RelphotError, match="note"):
        add_rule(test_conn, Rule(rule_id=None, archive="T80S", night_label="1", reason="other",
                                 note=" "))


def test_dry_run_needs_no_database(archive) -> None:
    reports = dry_run_scan(list(default_archives(archive).values()), workers=2)
    by_night = {r.night_label: r for r in reports}
    assert by_night["20251204"].statuses == {
        "dropped_astrometry": 1, "failed_reduction": 2, "reduced": 2, "not_processed": 2,
        "calibration": 1,
    }
    assert by_night["20251204"].n_files == 8
    assert by_night["20260110"].statuses == {"excluded": 2, "calibration": 1}
    assert by_night["20260110"].marker.startswith("T80S 20260110")
    assert by_night["20260119"].statuses == {"not_processed": 3, "reduced": 2}
    assert by_night["20251202"].statuses == {"not_processed": 3, "calibration": 1}
