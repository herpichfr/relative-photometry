"""A night a person VAR-rejected is left out of the object's period fits, nothing more.

``relphot.user_night_review.var_verdict = 'REJECTED'`` of one night means the photometry of that
night is not reliable for variability. It leaves that night's light curve out of the object's
combined periodogram, tied and per-night-normalised series, LS + Fourier period estimate and
guided estimates, and out of the choice of the best estimate (an older estimate fitted on that night
is stale); it never changes the object's variability flag or the other nights. The pure functions
are tested without a database; the rest needs RELPHOT_TEST_DSN (see tests/test_db_schema.py).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import psycopg
import pytest
from test_db_analyze import (
    _insert_detection,
    _insert_mn_run,
    _insert_night,
    _insert_object,
    _insert_star_night_and_lc,
    _long_period_task,
)

from relphot.config import Settings
from relphot.db.analyze import (
    _combined_series,
    _compute_object,
    _estimate_series,
    _period_estimate,
    _tied_series,
    analyze,
)
from relphot.db.connect import resolve_dsn
from relphot.db.refresh import refresh_objects
from relphot.db.schema import init_schema
from relphot.exceptions import ConfigError
from relphot.objflags import refresh_flags
from relphot.objperiod import refresh_period

# --------------------------------------------------------------------------
# pure functions: a task with a VAR-rejected night
# --------------------------------------------------------------------------


def _rejected_task(night_id: int = 2):
    return replace(_long_period_task(), var_rejected_night_ids=frozenset({night_id}))


def _night_set(night_idx) -> set[int]:
    return {int(n) for n in np.unique(night_idx)}


def test_var_nights_lists_every_night_but_the_rejected_ones() -> None:
    task = _rejected_task()
    assert [nd.night_id for nd in task.nights] == [1, 2, 3]
    assert [nd.night_id for nd in task.var_nights()] == [1, 3]
    assert [nd.night_id for nd in _long_period_task().var_nights()] == [1, 2, 3]


def test_the_series_leave_a_rejected_night_out_tied_and_untied() -> None:
    task = _rejected_task()
    assert _night_set(_tied_series(task, task.night_ties)[5]) == {1, 3}
    tied = _combined_series(task)
    assert tied[3] == "tied-mag" and _night_set(tied[5]) == {1, 3}
    untied = _combined_series(replace(task, tie=None))
    assert untied[3] == "night-normalised" and _night_set(untied[5]) == {1, 3}
    estimate = _estimate_series(task)
    assert estimate[3] == "tied-mag" and _night_set(estimate[5]) == {1, 3}


def test_the_period_estimate_records_the_nights_it_used() -> None:
    est = _period_estimate(_rejected_task())
    assert est is not None
    assert est["night_ids"] == [1, 3] and est["n_nights"] == 2 and est["input"] == "tied"
    # a single-night guided request (reprocess) clears the exclusion itself; every night rejected
    # leaves nothing to fit
    every = replace(_long_period_task(), var_rejected_night_ids=frozenset({1, 2, 3}))
    assert _period_estimate(every) is None


def test_a_rejected_night_keeps_its_own_periodogram_and_leaves_the_combined_one() -> None:
    rows = _compute_object(_rejected_task()).periodograms
    scopes = {row[1] for row in rows}
    assert {"night:1", "night:2", "night:3", "combined"} <= scopes
    every_but_one = replace(_long_period_task(), var_rejected_night_ids=frozenset({2, 3}))
    assert "combined" not in {row[1] for row in _compute_object(every_but_one).periodograms}


# --------------------------------------------------------------------------
# the database
# --------------------------------------------------------------------------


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


_P = 2.5
_STARTS = (0.0, 1.1, 2.3, 3.4)


def _slow_variable(conn, name: str) -> tuple[int, list[int]]:
    """A 2.5 d sinusoid on four nights a day apart, all tied by one multi-night run."""
    rng = np.random.default_rng(3)
    obj_id = _insert_object(conn, name)
    mn_run = _insert_mn_run(conn, f"mn_{name}")
    nights = []
    for i, t0 in enumerate(_STARTS):
        night_id = _insert_night(conn, f"{name}_{i}")
        t = 2460000.0 + np.sort(t0 + rng.uniform(0.0, 0.5, 120))
        mag = 15.0 + 0.15 * np.sin(2 * np.pi * (t - 2460000.0) / _P) + rng.normal(0, 0.003, 120)
        flux = 10.0 ** (-0.4 * (mag - np.median(mag)))
        _insert_star_night_and_lc(conn, obj_id, night_id, i, t, flux, np.full_like(t, 0.003) * flux)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO relphot.tie (mn_run_id, obj_id, night_id, mag, mag_err) "
                "VALUES (%s, %s, %s, %s, 0.005)",
                (mn_run, obj_id, night_id, float(np.median(mag))),
            )
        nights.append(night_id)
    conn.commit()
    return obj_id, nights


def _review(conn, obj_id: int, night_id: int, verdict: str, *, stamp: bool = False) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.user_night_review (obj_id, night_id, var_verdict) "
            "VALUES (%s, %s, %s)",
            (obj_id, night_id, verdict),
        )
        if stamp:
            cur.execute(
                "UPDATE relphot.object SET var_reviewed_at = now() WHERE obj_id = %s", (obj_id,)
            )
    conn.commit()


def _estimates(conn, obj_id: int) -> list[tuple]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT night_ids, n_nights, input, period FROM relphot.period_estimate "
            "WHERE obj_id = %s AND method = 'LS' ORDER BY n_nights",
            (obj_id,),
        )
        return cur.fetchall()


def _object_row(conn, obj_id: int) -> tuple:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT is_var, var_source, period, period_source, period_n_nights, amplitude "
            "FROM relphot.object WHERE obj_id = %s",
            (obj_id,),
        )
        return cur.fetchone()


def test_analyze_fits_the_other_nights_after_a_rejection_and_retargets_once(test_conn) -> None:
    obj, (a, b, c, d) = _slow_variable(test_conn, "mixed")
    _insert_detection(test_conn, obj, a, "variable")  # makes it a candidate of the default run
    _review(test_conn, obj, a, "CONFIRMED")
    analyze(test_conn, settings=Settings(), workers=1)
    test_conn.commit()
    ((ids4, n4, input4, _period4),) = _estimates(test_conn, obj)
    assert sorted(ids4) == sorted([a, b, c, d]) and (n4, input4) == (4, "tied")
    assert analyze(test_conn, settings=Settings(), workers=1).n_objects == 0  # nothing dirty

    # night B is rejected: the object is a variable still, and its period is fitted again, once,
    # on the other three nights; the four-night row stays as history
    _review(test_conn, obj, b, "REJECTED", stamp=True)
    assert analyze(test_conn, settings=Settings(), workers=1).n_objects == 1
    test_conn.commit()
    rows = _estimates(test_conn, obj)
    assert [r[1] for r in rows] == [3, 4]
    ids3, _n3, input3, period3 = rows[0]
    assert sorted(ids3) == sorted([a, c, d]) and input3 == "tied"
    assert period3 == pytest.approx(_P, abs=0.1)
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT scope, input FROM relphot.periodogram WHERE obj_id = %s AND method = 'LS'",
            (obj,),
        )
        scopes = dict(cur.fetchall())
    assert f"night:{b}" in scopes  # the rejected night's own periodogram stays
    assert scopes["combined"] == "tied-mag"
    is_var, var_source, period, period_source, n_nights, _amp = _object_row(test_conn, obj)
    assert (is_var, var_source) == (True, "manual")
    # the stale four-night estimate used the rejected night: PERIOD comes from the three-night one
    assert (period_source, n_nights) == ("LS", 3)
    assert period == pytest.approx(period3)
    assert analyze(test_conn, settings=Settings(), workers=1).n_objects == 0  # once


def test_a_rejected_night_is_no_reason_for_the_object_to_stop_being_a_variable(test_conn) -> None:
    obj, (a, b, c, d) = _slow_variable(test_conn, "flags")

    def is_var() -> tuple[bool, str]:
        refresh_flags(test_conn, [obj])
        test_conn.commit()
        return _object_row(test_conn, obj)[:2]

    _review(test_conn, obj, a, "CONFIRMED")
    _review(test_conn, obj, b, "REJECTED")
    assert is_var() == (True, "manual")  # CONFIRMED on A, REJECTED on B, nothing on C and D
    with test_conn.cursor() as cur:
        cur.execute("DELETE FROM relphot.user_night_review WHERE night_id = %s", (a,))
    for night in (a, c, d):
        _review(test_conn, obj, night, "REJECTED")
    assert is_var() == (False, "manual")  # every night rejected, no other evidence
    with test_conn.cursor() as cur:
        cur.execute("DELETE FROM relphot.user_night_review WHERE night_id = %s", (d,))
    _insert_detection(test_conn, obj, d, "variable")  # an automatic event on a night nobody judged
    test_conn.commit()
    assert is_var() == (True, "manual")


def _insert_estimate(conn, obj_id: int, night_ids: list[int], period: float) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.period_estimate (obj_id, computed_at, method, input, night_ids, "
            "n_nights, period, period_err, fap, verify_status) "
            "VALUES (%s, now(), 'LS', 'tied', %s, %s, %s, 0.01, 1e-6, 'no_literature')",
            (obj_id, night_ids, len(night_ids), period),
        )
    conn.commit()


def test_an_estimate_fitted_on_a_rejected_night_is_not_the_best_one(test_conn) -> None:
    obj, (a, b, c, d) = _slow_variable(test_conn, "stale")
    _insert_estimate(test_conn, obj, [a, b, c, d], 2.0)
    _insert_estimate(test_conn, obj, [a, c, d], 2.5)
    refresh_period(test_conn, [obj])
    test_conn.commit()
    assert _object_row(test_conn, obj)[2:5] == (2.0, "LS", 4)  # most nights wins

    _review(test_conn, obj, b, "REJECTED")
    refresh_period(test_conn, [obj])
    test_conn.commit()
    assert _object_row(test_conn, obj)[2:5] == (2.5, "LS", 3)


def test_a_rejected_nights_variable_event_is_no_evidence_of_period_or_amplitude(test_conn) -> None:
    obj, (a, b, c, _d) = _slow_variable(test_conn, "events")
    with test_conn.cursor() as cur:
        for night, period, amplitude, status in (
            (a, 9.0, 0.9, "REJECTED"), (b, 3.0, 0.2, "UNCONFIRMED"), (c, 5.0, 0.1, "UNCONFIRMED"),
        ):
            cur.execute(
                "INSERT INTO relphot.detection (obj_id, night_id, kind, snr, period, amplitude, "
                "status) VALUES (%s, %s, 'variable', 10.0, %s, %s, %s)",
                (obj, night, period, amplitude, status),
            )
    test_conn.commit()
    refresh_objects(test_conn, [obj])
    test_conn.commit()
    _is_var, _src, period, period_source, _n, amplitude = _object_row(test_conn, obj)
    assert (period, period_source) == (4.0, "night-LS")  # median of 3.0 and 5.0
    assert amplitude == pytest.approx(0.2)
