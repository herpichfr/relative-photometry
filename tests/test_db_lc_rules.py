"""Tests of the light-curve rules of the automatic verdict pass, relphot.db.lc_rules: PSF_SYSTEMATIC
(the light curve follows the per-frame PSF width) and DATA_GAP (a dip not observed on one side of a
gap in the night's data). The numerics need no database; the pass itself runs on the live test
database (see tests/test_db_schema.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import psycopg
import pytest
from test_db_analyze import _insert_star_night_and_lc
from test_db_coincidence import T0, _detection, _event, _night, _object

from relphot.config import DbSettings
from relphot.db.coincidence import update_auto_verdicts
from relphot.db.connect import resolve_dsn
from relphot.db.lc_rules import (
    data_gap_reasons,
    find_gaps,
    gap_verdict,
    psf_systematic_reasons,
    psf_systematic_verdict,
)
from relphot.db.schema import init_schema
from relphot.exceptions import ConfigError

CADENCE = 130.0 / 86400.0  # 130 s, in days
GAP = 20.0 / 1440.0  # the pause between frames 11 and 12 (about the 20251222 one), in days
N_FRAMES = 40
FRAME_T = np.array([T0 + k * CADENCE + (GAP if k >= 12 else 0.0) for k in range(N_FRAMES)])
FRAME_IDX = np.arange(N_FRAMES)
T_GAP_MID = 0.5 * (FRAME_T[11] + FRAME_T[12])


# ---- DATA_GAP numerics -------------------------------------------------------------------------


def test_find_gaps_uses_the_larger_of_the_cadence_multiple_and_the_minimum_minutes() -> None:
    gaps = find_gaps(FRAME_T, FRAME_IDX)
    assert [(g.frame_before, g.frame_after) for g in gaps] == [(11, 12)]
    assert gaps[0].minutes == pytest.approx(130.0 / 60.0 + 20.0, abs=1e-6)
    # a shorter minimum alone does not make an ordinary spacing a gap (3 cadences still apply)
    short = replace(DbSettings(), auto_gap_min_minutes=0.0)
    assert [(g.frame_before, g.frame_after) for g in find_gaps(FRAME_T, FRAME_IDX, short)] == [
        (11, 12)
    ]
    # a gap shorter than the minimum is none
    longer = replace(DbSettings(), auto_gap_min_minutes=30.0)
    assert find_gaps(FRAME_T, FRAME_IDX, longer) == []
    even = T0 + np.arange(30) * CADENCE
    assert find_gaps(even, np.arange(30)) == []
    assert find_gaps(even[:2], np.arange(2)) == []


def test_gap_verdict_fires_for_a_centre_time_in_the_gap() -> None:
    gaps = find_gaps(FRAME_T, FRAME_IDX)
    why = gap_verdict(T_GAP_MID, 0.3, FRAME_T, gaps)
    assert why is not None
    assert why.startswith("dip in data gap: its whole window falls in a 22 min gap")
    assert "between frames 11 and 12" in why and "0 epochs of the window before" in why


def test_gap_verdict_fires_when_the_ingress_or_the_egress_is_in_the_gap() -> None:
    gaps = find_gaps(FRAME_T, FRAME_IDX)
    # window 1 h long, starting in the gap: ingress unobserved (and the centre time is outside)
    tc_in = FRAME_T[12] + 0.01
    why = gap_verdict(tc_in, 1.0, FRAME_T, gaps)
    assert why is not None and "its ingress falls in a 22 min gap" in why
    # window ending in the gap: egress unobserved
    tc_out = FRAME_T[11] - 0.01
    why = gap_verdict(tc_out, 1.0, FRAME_T, gaps)
    assert why is not None and "its egress falls in a 22 min gap" in why
    # a centre time in the gap and the ingress in it too
    why = gap_verdict(T_GAP_MID + 0.004, 0.4, FRAME_T, gaps)
    assert why is not None and "its ingress and its centre time fall in" in why


def test_gap_verdict_keeps_a_dip_sampled_on_both_sides_of_the_gap() -> None:
    gaps = find_gaps(FRAME_T, FRAME_IDX)
    # a 1.5 h event with the gap in the middle: ingress and egress are both observed
    assert gap_verdict(T_GAP_MID, 1.5, FRAME_T, gaps) is None
    # a window that ends at the last frame before the gap, or starts at the first one after
    hi = FRAME_T[11]
    assert gap_verdict(hi - 0.4 / 48.0 - 1e-6, 0.4, FRAME_T, gaps) is None  # window ends at hi
    lo = FRAME_T[12]
    assert gap_verdict(lo + 0.4 / 48.0 + 1e-6, 0.4, FRAME_T, gaps) is None  # starts at lo
    # far from the gap
    assert gap_verdict(FRAME_T[30], 0.8, FRAME_T, gaps) is None
    # one epoch each side is enough by default, two are demanded when asked
    one_side = gap_verdict(T_GAP_MID, 0.45, FRAME_T, gaps, 1)
    assert one_side is None
    assert gap_verdict(T_GAP_MID, 0.45, FRAME_T, gaps, 3) is not None


def test_gap_verdict_ignores_events_without_a_window() -> None:
    gaps = find_gaps(FRAME_T, FRAME_IDX)
    assert gap_verdict(float("nan"), 1.0, FRAME_T, gaps) is None
    assert gap_verdict(T_GAP_MID, 0.0, FRAME_T, gaps) is None
    assert gap_verdict(T_GAP_MID, 1.0, FRAME_T, []) is None


# ---- PSF_SYSTEMATIC numerics -------------------------------------------------------------------


def _psf_widths(seed: int = 4) -> np.ndarray:
    return 3.5 + 0.2 * np.random.default_rng(seed).normal(size=N_FRAMES)


def test_psf_verdict_fires_for_a_light_curve_that_follows_the_width() -> None:
    p = _psf_widths()
    flux = 1.0 + 0.05 * (p - p.mean())
    err = np.full(N_FRAMES, 0.003)
    v = psf_systematic_verdict(FRAME_T, flux, err, p, FRAME_T[25], 0.6)
    assert v is not None and v.fired and v.corr_hit
    assert v.r > 0.99 and v.n == N_FRAMES


def test_psf_verdict_keeps_a_dip_the_width_does_not_explain() -> None:
    p = _psf_widths()
    rng = np.random.default_rng(11)
    box = np.abs(FRAME_T - FRAME_T[25]) <= 0.3 / 24.0
    flux = 1.0 - 0.06 * box + 0.003 * rng.normal(size=N_FRAMES)
    err = np.full(N_FRAMES, 0.003)
    v = psf_systematic_verdict(FRAME_T, flux, err, p, FRAME_T[25], 0.6)
    assert v is not None and not v.fired
    assert abs(v.r) < 0.8 and v.retained > 0.7


def test_psf_verdict_fires_when_most_of_the_dip_is_explained_by_the_width() -> None:
    # the width has a step of its own exactly in the event window; the flux follows the step
    # plus a small independent trend, so |r| over the night is below the threshold but the
    # dip is gone once the width is regressed
    p = np.full(N_FRAMES, 3.5)
    box = np.abs(FRAME_T - FRAME_T[25]) <= 0.3 / 24.0
    p[box] = 3.0
    rng = np.random.default_rng(5)
    p = p + 0.01 * rng.normal(size=N_FRAMES)
    flux = 1.0 + 0.1 * (p - 3.5) + 0.02 * rng.normal(size=N_FRAMES)
    err = np.full(N_FRAMES, 0.02)
    settings = replace(DbSettings(), auto_psf_corr_min=1.0)  # the correlation test cannot fire
    v = psf_systematic_verdict(FRAME_T, flux, err, p, FRAME_T[25], 0.6, settings)
    assert v is not None and not v.corr_hit and v.retained_hit and v.fired
    assert v.retained < 0.3


def test_psf_verdict_needs_enough_epochs_with_a_width() -> None:
    p = _psf_widths()
    flux = 1.0 + 0.05 * (p - p.mean())
    err = np.full(N_FRAMES, 0.003)
    p_few = p.copy()
    p_few[5:] = np.nan  # five epochs only
    assert psf_systematic_verdict(FRAME_T, flux, err, p_few, FRAME_T[25], 0.6) is None
    flat_width = np.full(N_FRAMES, 3.5)
    assert psf_systematic_verdict(FRAME_T, flux, err, flat_width, FRAME_T[25], 0.6) is None


# ---- the pass, on the live test database --------------------------------------------------------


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


def _gap_night(conn: psycopg.Connection, root: Path, with_csv: bool = True) -> int:
    """A night of 40 frames with a 20 min gap after frame 11; file paths under ``root/psf``."""
    psf_dir = root / "psf"
    psf_dir.mkdir(parents=True, exist_ok=True)
    p = _psf_widths()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.night (telescope, night_date, label, source_dir, loaded_at) "
            "VALUES ('T80S', '2025-01-01', %s, %s, now()) RETURNING night_id",
            (root.name, str(root)),
        )
        (night_id,) = cur.fetchone()
        for k, t in enumerate(FRAME_T):
            cur.execute(
                "INSERT INTO relphot.frame (night_id, frame_index, file_name, file_path, bjd_tdb, "
                "kept) VALUES (%s, %s, %s, %s, %s, true)",
                (night_id, k, f"TOO-{k:03d}_proc.fits", str(psf_dir / f"TOO-{k:03d}_proc.fits"),
                 float(t)),
            )
    if with_csv:
        rows = ["stem,psf_fwhm,faintzp_a,faintzp_sigma,n_stars_used,fallback,status"]
        rows += [f"TOO-{k:03d},{p[k]:.5f},0,0.005,1000,0,ok" for k in range(N_FRAMES)]
        (psf_dir / "psf_faint_zp.csv").write_text("\n".join(rows) + "\n")
    return night_id


def _object_with_lc(conn, night_id: int, name: str, flux: np.ndarray, star_id: int) -> int:
    obj = _object(conn, name)
    _insert_star_night_and_lc(
        conn, obj, night_id, star_id, FRAME_T, flux, np.full(N_FRAMES, 0.003)
    )
    return obj


def _flat_dip(seed: int, tc: float, dur_h: float, depth: float = 0.06) -> np.ndarray:
    rng = np.random.default_rng(seed)
    box = np.abs(FRAME_T - tc) <= dur_h / 48.0
    return 1.0 - depth * box + 0.003 * rng.normal(size=N_FRAMES)


def test_psf_rule_fires_on_a_width_following_event_and_not_on_a_real_looking_dip(
    test_conn, tmp_path
) -> None:
    night = _gap_night(test_conn, tmp_path / "n1")
    p = _psf_widths()
    follower = _object_with_lc(test_conn, night, "follow", 1.0 + 0.05 * (p - p.mean()), 1)
    clean = _object_with_lc(test_conn, night, "clean", _flat_dip(3, FRAME_T[25], 0.6), 2)
    d_follow = _event(test_conn, follower, night, FRAME_T[25], 0.6, 0.05)
    d_clean = _event(test_conn, clean, night, FRAME_T[25], 0.6, 0.06)
    with test_conn.cursor() as cur:
        reasons = psf_systematic_reasons(cur, night)
    assert set(reasons) == {d_follow}
    assert reasons[d_follow].startswith("PSF systematic: the light curve follows the per-frame PSF")
    assert "r = +" in reasons[d_follow] and "psf_fwhm" in reasons[d_follow]
    assert d_clean not in reasons


def test_psf_rule_is_skipped_on_a_night_without_the_csv_and_when_switched_off(
    test_conn, tmp_path
) -> None:
    night = _gap_night(test_conn, tmp_path / "n2", with_csv=False)
    p = _psf_widths()
    follower = _object_with_lc(test_conn, night, "follow", 1.0 + 0.05 * (p - p.mean()), 1)
    _event(test_conn, follower, night, FRAME_T[25], 0.6, 0.05)
    with test_conn.cursor() as cur:
        assert psf_systematic_reasons(cur, night) == {}
    report = update_auto_verdicts(test_conn, [night])
    assert report.n_psf_systematic == 0 and report.n_rejected == 0

    night2 = _gap_night(test_conn, tmp_path / "n3", with_csv=True)
    follower2 = _object_with_lc(test_conn, night2, "follow2", 1.0 + 0.05 * (p - p.mean()), 1)
    _event(test_conn, follower2, night2, FRAME_T[25], 0.6, 0.05)
    off = replace(DbSettings(), auto_psf_enabled=False)
    with test_conn.cursor() as cur:
        assert psf_systematic_reasons(cur, night2, (), off) == {}
        assert len(psf_systematic_reasons(cur, night2)) == 1


def test_a_vetted_event_is_not_judged_and_the_pass_writes_only_the_auto_columns(
    test_conn, tmp_path
) -> None:
    night = _gap_night(test_conn, tmp_path / "n4")
    p = _psf_widths()
    obj_a = _object_with_lc(test_conn, night, "a", 1.0 + 0.05 * (p - p.mean()), 1)
    obj_b = _object_with_lc(test_conn, night, "b", 1.0 + 0.04 * (p - p.mean()), 2)
    det_a = _event(test_conn, obj_a, night, FRAME_T[25], 0.6, 0.05)
    det_b = _event(test_conn, obj_b, night, FRAME_T[25], 0.6, 0.05, status="CONFIRMED")
    report = update_auto_verdicts(test_conn, [night], skip_det_ids=[det_b])
    assert report.n_psf_systematic == 1 and report.n_rejected == 1
    status_a, auto_a, why_a = _detection(test_conn, det_a)
    assert status_a in (None, "UNCONFIRMED") and auto_a == "REJECTED"
    assert why_a.startswith("PSF systematic")
    assert _detection(test_conn, det_b) == ("CONFIRMED", None, None)
    # without the skip a person's CONFIRMED stays, the automatic verdict is still written
    again = update_auto_verdicts(test_conn, [night])
    assert again.n_psf_systematic == 2
    assert _detection(test_conn, det_b)[0] == "CONFIRMED"
    assert _detection(test_conn, det_b)[1] == "REJECTED"
    # idempotent
    third = update_auto_verdicts(test_conn, [night])
    assert third.n_psf_systematic == 2 and third.changed_obj_ids == []


def test_gap_rule_fires_for_a_centre_time_in_the_gap_and_keeps_a_well_sampled_dip(
    test_conn, tmp_path
) -> None:
    night = _gap_night(test_conn, tmp_path / "n5", with_csv=False)
    objs = {
        name: _object_with_lc(test_conn, night, name, _flat_dip(k, tc, dur), k)
        for k, (name, tc, dur) in enumerate(
            [
                ("in_gap", T_GAP_MID, 0.3),
                ("ingress_in_gap", FRAME_T[12] + 0.01, 1.0),
                ("straddling", T_GAP_MID, 1.5),
                ("far", FRAME_T[30], 0.8),
            ],
            start=1,
        )
    }
    dets = {
        "in_gap": _event(test_conn, objs["in_gap"], night, T_GAP_MID, 0.3, 0.06),
        "ingress_in_gap": _event(
            test_conn, objs["ingress_in_gap"], night, FRAME_T[12] + 0.01, 1.0, 0.06
        ),
        "straddling": _event(test_conn, objs["straddling"], night, T_GAP_MID, 1.5, 0.06),
        "far": _event(test_conn, objs["far"], night, FRAME_T[30], 0.8, 0.06),
    }
    with test_conn.cursor() as cur:
        reasons = data_gap_reasons(cur, night)
        assert data_gap_reasons(cur, night, (dets["in_gap"],)).keys() == {dets["ingress_in_gap"]}
        off = replace(DbSettings(), auto_gap_enabled=False)
        assert data_gap_reasons(cur, night, (), off) == {}
    assert set(reasons) == {dets["in_gap"], dets["ingress_in_gap"]}
    report = update_auto_verdicts(test_conn, [night])
    assert report.n_data_gap == 2 and report.n_rejected == 2
    assert _detection(test_conn, dets["straddling"])[1:] == (None, None)
    assert _detection(test_conn, dets["far"])[1:] == (None, None)
    assert _detection(test_conn, dets["in_gap"])[2].startswith("dip in data gap")


def test_gap_rule_does_nothing_on_a_night_without_a_gap(test_conn) -> None:
    night = _night(test_conn)  # 201 evenly spaced frames, no gap
    obj = _object(test_conn, "x")
    for k in range(3):
        _event(test_conn, obj, night, T0 + 0.1 + 0.05 * k, 1.0, 0.01)
    with test_conn.cursor() as cur:
        assert data_gap_reasons(cur, night) == {}
        assert psf_systematic_reasons(cur, night) == {}
    report = update_auto_verdicts(test_conn, [night])
    assert report.n_data_gap == 0 and report.n_psf_systematic == 0 and report.n_rejected == 0
