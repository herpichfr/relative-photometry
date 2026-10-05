"""One truth for a night's VAR verdict (schema v15) against a live PostgreSQL test database.

A night's VAR verdict (``relphot.user_night_review.var_verdict``) and the status of the object's
per-night variability events on that night are one value, like the EXOP verdict and the transit
events (``tests/test_db_supersede.py``, ``tests/test_objflags_events.py``). Needs RELPHOT_TEST_DSN
(see tests/test_db_schema.py's module docstring); skipped with an explicit reason when there is
none. The web's side of it is in tests/test_web.py, the migration's in tests/test_db_schema.py, the
VARIABILITY rule's use of a confirmed variable's period in tests/test_db_variability.py.
"""

from __future__ import annotations

import psycopg
import pytest

from relphot.db.analyze import _select_target_obj_ids
from relphot.db.connect import resolve_dsn
from relphot.db.load_night import _align_night_events
from relphot.db.schema import init_schema
from relphot.exceptions import ConfigError
from relphot.objflags import (
    NIGHT_VAR_KINDS,
    apply_night_verdict_to_events,
    sync_night_exop_from_events,
    sync_night_from_events,
)
from relphot.objperiod import refresh_derived, refresh_period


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


def _night(conn, label: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.night (telescope, night_date, label, source_dir, loaded_at) "
            "VALUES ('T80S', '2025-01-01', %s, %s, now()) RETURNING night_id",
            (label, f"/tmp/{label}"),
        )
        return cur.fetchone()[0]


def _star(conn, name: str, night_ids: list[int]) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.object (name, ra, dec, data_updated_at) "
            "VALUES (%s, 10.0, -20.0, now()) RETURNING obj_id",
            (name,),
        )
        (obj_id,) = cur.fetchone()
        for i, night_id in enumerate(night_ids):
            cur.execute(
                "INSERT INTO relphot.star_night (obj_id, night_id, star_id, tile, mag, "
                "best_aperture, n_epochs) VALUES (%s, %s, %s, 0, 15.0, 1, 100)",
                (obj_id, night_id, obj_id * 10 + i),
            )
    return obj_id


def _event(conn, obj_id: int, night_id: int, kind: str = "variable",
           status: str | None = None) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.detection (obj_id, night_id, kind, snr, tc_bjd_tdb, duration_h, "
            "status) VALUES (%s, %s, %s, 9.0, 2460000.1, 2.0, COALESCE(%s, 'UNCONFIRMED')) "
            "RETURNING det_id",
            (obj_id, night_id, kind, status),
        )
        return cur.fetchone()[0]


def _statuses(conn, *det_ids: int) -> list[str]:
    conn.commit()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT det_id, status FROM relphot.detection WHERE det_id = ANY(%s)", (list(det_ids),)
        )
        by_id = dict(cur.fetchall())
    return [by_id[i] for i in det_ids]


def _reviews(conn, obj_id: int) -> list[tuple]:
    conn.commit()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT night_id, exop_verdict, var_verdict, note FROM relphot.user_night_review "
            "WHERE obj_id = %s ORDER BY night_id",
            (obj_id,),
        )
        return cur.fetchall()


def _stamp(conn, obj_id: int):
    conn.commit()
    with conn.cursor() as cur:
        cur.execute("SELECT var_reviewed_at FROM relphot.object WHERE obj_id = %s", (obj_id,))
        return cur.fetchone()[0]


def _set(conn, det_id: int, status: str) -> None:
    with conn.cursor() as cur:
        cur.execute("UPDATE relphot.detection SET status = %s WHERE det_id = %s", (status, det_id))


# --------------------------------------------------------------------------
# events -> night
# --------------------------------------------------------------------------


def test_the_var_verdict_follows_the_variability_events_of_the_night(test_conn) -> None:
    n1, n2 = _night(test_conn, "n1"), _night(test_conn, "n2")
    star = _star(test_conn, "A", [n1, n2])
    e1, e2 = _event(test_conn, star, n1), _event(test_conn, star, n1)
    other_night = _event(test_conn, star, n2)
    test_conn.commit()
    assert _stamp(test_conn, star) is None

    def sync(pairs=None):
        with test_conn.cursor() as cur:
            return sync_night_from_events(cur, "var", pairs or {(star, n1)})

    # one open event: no verdict, and nothing is written
    assert sync() == [{"obj_id": star, "night_id": n1, "var": None}]
    assert _reviews(test_conn, star) == [] and _stamp(test_conn, star) is None

    _set(test_conn, e1, "CONFIRMED")
    assert sync() == [{"obj_id": star, "night_id": n1, "var": "CONFIRMED"}]
    assert _reviews(test_conn, star) == [(n1, None, "CONFIRMED", None)]
    first = _stamp(test_conn, star)
    assert first is not None

    # the same answer again changes nothing, the stamp included
    sync()
    assert _stamp(test_conn, star) == first

    # every event REJECTED: the night is REJECTED, and the stamp moves
    _set(test_conn, e1, "REJECTED")
    _set(test_conn, e2, "REJECTED")
    assert sync() == [{"obj_id": star, "night_id": n1, "var": "REJECTED"}]
    assert _reviews(test_conn, star) == [(n1, None, "REJECTED", None)]
    second = _stamp(test_conn, star)
    assert second > first

    # an event reopened: no verdict again; the row, left with nothing, is deleted
    _set(test_conn, e2, "UNCONFIRMED")
    assert sync() == [{"obj_id": star, "night_id": n1, "var": None}]
    assert _reviews(test_conn, star) == []
    assert _stamp(test_conn, star) > second
    # the other night was never looked at
    assert _statuses(test_conn, other_night) == ["UNCONFIRMED"]


def test_a_note_and_an_exop_verdict_survive_the_var_sync(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    event = _event(test_conn, star, n1, status="REJECTED")
    with test_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.user_night_review (obj_id, night_id, exop_verdict, var_verdict, "
            "note) VALUES (%s, %s, 'CONFIRMED', 'REJECTED', 'keep me')",
            (star, n1),
        )
    test_conn.commit()
    _set(test_conn, event, "UNCONFIRMED")
    with test_conn.cursor() as cur:
        assert sync_night_from_events(cur, "var", {(star, n1)})[0]["var"] is None
    assert _reviews(test_conn, star) == [(n1, "CONFIRMED", None, "keep me")]


def test_a_night_without_variability_events_keeps_its_var_verdict(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    with test_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.user_night_review (obj_id, night_id, var_verdict, exop_verdict) "
            "VALUES (%s, %s, 'CONFIRMED', 'REJECTED')",
            (star, n1),
        )
    test_conn.commit()
    with test_conn.cursor() as cur:
        assert sync_night_from_events(cur, "var", {(star, n1)}) == []
        assert sync_night_exop_from_events(cur, {(star, n1)}) == []
    assert _reviews(test_conn, star) == [(n1, "REJECTED", "CONFIRMED", None)]
    assert _stamp(test_conn, star) is None


def test_the_two_flags_read_their_own_kinds_and_the_exop_form_is_unchanged(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    transit = _event(test_conn, star, n1, kind="transit", status="REJECTED")
    variable = _event(test_conn, star, n1, kind="variable", status="CONFIRMED")
    with test_conn.cursor() as cur:
        assert sync_night_exop_from_events(cur, {(star, n1)}) == [
            {"obj_id": star, "night_id": n1, "exop": "REJECTED"}
        ]
        assert sync_night_from_events(cur, "var", {(star, n1)}) == [
            {"obj_id": star, "night_id": n1, "var": "CONFIRMED"}
        ]
        with pytest.raises(ValueError, match="unknown flag"):
            sync_night_from_events(cur, "class", {(star, n1)})
    assert _reviews(test_conn, star) == [(n1, "REJECTED", "CONFIRMED", None)]
    # only the VAR verdict stamps the object
    assert _stamp(test_conn, star) is not None
    assert _statuses(test_conn, transit, variable) == ["REJECTED", "CONFIRMED"]
    # only 'variable' is stored per night: the other kinds belong to a multi-night run
    assert "variable" in NIGHT_VAR_KINDS


# --------------------------------------------------------------------------
# night -> events
# --------------------------------------------------------------------------


def test_the_night_var_verdict_sets_its_variability_events_only(test_conn) -> None:
    n1, n2 = _night(test_conn, "n1"), _night(test_conn, "n2")
    star = _star(test_conn, "A", [n1, n2])
    e1, e2 = _event(test_conn, star, n1), _event(test_conn, star, n1)
    other_night = _event(test_conn, star, n2)
    transit = _event(test_conn, star, n1, kind="transit")
    test_conn.commit()

    def apply(previous, new):
        with test_conn.cursor() as cur:
            return apply_night_verdict_to_events(cur, "var", star, [(n1, previous, new)])

    assert apply(None, "REJECTED") == [e1, e2]
    assert _statuses(test_conn, e1, e2, other_night, transit) == [
        "REJECTED", "REJECTED", "UNCONFIRMED", "UNCONFIRMED"
    ]
    # all REJECTED: CONFIRMED confirms them all; with one open, a person's rejection stands
    assert apply("REJECTED", "CONFIRMED") == [e1, e2]
    _set(test_conn, e1, "REJECTED")
    _set(test_conn, e2, "UNCONFIRMED")
    assert apply(None, "CONFIRMED") == [e2]
    assert _statuses(test_conn, e1, e2) == ["REJECTED", "CONFIRMED"]
    # back to automatic: only what carried the cleared verdict is reset
    assert apply("CONFIRMED", None) == [e2]
    assert _statuses(test_conn, e1, e2) == ["REJECTED", "UNCONFIRMED"]
    assert apply("REJECTED", "REJECTED") == []
    # the same verdict through the EXOP form touches the transit event, never the variability ones
    with test_conn.cursor() as cur:
        assert apply_night_verdict_to_events(cur, "exop", star, [(n1, None, "CONFIRMED")]) == [
            transit
        ]
    assert _statuses(test_conn, e1, e2, transit) == ["REJECTED", "UNCONFIRMED", "CONFIRMED"]


def test_a_reloaded_night_gives_a_new_variability_event_the_night_verdict(test_conn) -> None:
    n1, n2 = _night(test_conn, "n1"), _night(test_conn, "n2")
    star = _star(test_conn, "A", [n1, n2])
    rejected_by_person = _event(test_conn, star, n1, status="REJECTED")
    new_event = _event(test_conn, star, n1)  # the reload created it, no saved review reached it
    untouched = _event(test_conn, star, n2)
    quiet = _star(test_conn, "B", [n1])
    quiet_event = _event(test_conn, quiet, n1)
    with test_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.user_night_review (obj_id, night_id, var_verdict) "
            "VALUES (%s, %s, 'CONFIRMED')",
            (star, n1),
        )
    test_conn.commit()
    with test_conn.cursor() as cur:
        assert _align_night_events(cur, n1) == 1
        assert _align_night_events(cur, n1) == 0  # nothing left to set
    assert _statuses(test_conn, rejected_by_person, new_event, untouched, quiet_event) == [
        "REJECTED", "CONFIRMED", "UNCONFIRMED", "UNCONFIRMED"
    ]
    # a verdict in the middle of an event-less night (an EXOP-only one) is none of its business
    assert _reviews(test_conn, star) == [(n1, None, "CONFIRMED", None)]


def _exop_verdict(conn, obj_id: int, night_id: int, verdict: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.user_night_review (obj_id, night_id, exop_verdict) "
            "VALUES (%s, %s, %s)",
            (obj_id, night_id, verdict),
        )
    conn.commit()


def test_a_reloaded_night_rejects_a_new_transit_under_a_rejected_exop_verdict(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    old = _event(test_conn, star, n1, kind="transit", status="REJECTED")
    new = _event(test_conn, star, n1, kind="transit")
    _exop_verdict(test_conn, star, n1, "REJECTED")
    with test_conn.cursor() as cur:
        assert _align_night_events(cur, n1) == 1
        assert _align_night_events(cur, n1) == 0
    assert _statuses(test_conn, old, new) == ["REJECTED", "REJECTED"]


def test_a_confirmed_night_with_its_confirmed_transit_keeps_a_new_one_open(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    kept = _event(test_conn, star, n1, kind="transit", status="CONFIRMED")
    new = _event(test_conn, star, n1, kind="transit")
    _exop_verdict(test_conn, star, n1, "CONFIRMED")
    with test_conn.cursor() as cur:
        assert _align_night_events(cur, n1) == 0
    assert _statuses(test_conn, kept, new) == ["CONFIRMED", "UNCONFIRMED"]


def test_a_confirmed_night_whose_confirmed_transit_was_lost_confirms_the_new_one(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    new = _event(test_conn, star, n1, kind="transit")
    _exop_verdict(test_conn, star, n1, "CONFIRMED")
    with test_conn.cursor() as cur:
        assert _align_night_events(cur, n1) == 1
    assert _statuses(test_conn, new) == ["CONFIRMED"]


def test_the_reload_alignment_leaves_a_superseded_transit_alone(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    active = _event(test_conn, star, n1, kind="transit")
    superseded = _event(test_conn, star, n1, kind="transit")
    with test_conn.cursor() as cur:
        cur.execute(
            "UPDATE relphot.detection SET superseded_by = %s WHERE det_id = %s",
            (active, superseded),
        )
    _exop_verdict(test_conn, star, n1, "REJECTED")
    with test_conn.cursor() as cur:
        assert _align_night_events(cur, n1) == 1
    assert _statuses(test_conn, active, superseded) == ["REJECTED", "UNCONFIRMED"]


# --------------------------------------------------------------------------
# the analyze selection: a VAR verdict re-targets the object once
# --------------------------------------------------------------------------


def _periodogram(conn, obj_id: int, computed_at: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.periodogram (obj_id, scope, method, fmin, df, n, power, "
            "peak_period, peak_power, fap, computed_at) VALUES "
            "(%s, 'combined', 'LS', 0.1, 0.01, 2, %s, 1.2, 0.9, 1e-6, %s)",
            (obj_id, [0.1, 0.9], computed_at),
        )


def test_the_dirty_selection_retargets_an_object_once_after_a_var_verdict(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    _event(test_conn, star, n1)  # a candidate
    with test_conn.cursor() as cur:
        cur.execute(
            "UPDATE relphot.object SET data_updated_at = '2025-05-01 00:00+00' WHERE obj_id = %s",
            (star,),
        )
    _periodogram(test_conn, star, "2025-06-01 00:00+00")
    test_conn.commit()

    def dirty() -> list[int]:
        return _select_target_obj_ids(test_conn, all_candidates=False, obj_ids=None)

    def stamp(value: str | None) -> None:
        with test_conn.cursor() as cur:
            cur.execute(
                "UPDATE relphot.object SET var_reviewed_at = %s WHERE obj_id = %s", (value, star)
            )
        test_conn.commit()

    assert dirty() == []  # analysed after its last data
    stamp("2025-05-15 00:00+00")
    assert dirty() == []  # a verdict from before the last analysis is already in it
    stamp("2025-06-02 00:00+00")
    assert dirty() == [star]  # a verdict since: fit again ...
    with test_conn.cursor() as cur:  # ... which writes new periodograms, as analyze does
        cur.execute("DELETE FROM relphot.periodogram WHERE obj_id = %s", (star,))
    _periodogram(test_conn, star, "2025-06-03 00:00+00")
    test_conn.commit()
    assert dirty() == []  # once
    stamp("2025-06-04 00:00+00")
    assert dirty() == [star]  # until the verdict changes again
    stamp(None)
    assert dirty() == []
    # and a clear through the helper does re-target it (the review row is gone, the stamp stays)
    with test_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.user_night_review (obj_id, night_id, var_verdict) "
            "VALUES (%s, %s, 'CONFIRMED')", (star, n1),
        )
        cur.execute("UPDATE relphot.detection SET status = 'CONFIRMED' WHERE obj_id = %s", (star,))
        sync_night_from_events(cur, "var", {(star, n1)})  # unchanged: no stamp
    test_conn.commit()
    assert _stamp(test_conn, star) is None
    with test_conn.cursor() as cur:
        cur.execute(
            "UPDATE relphot.detection SET status = 'UNCONFIRMED' WHERE obj_id = %s", (star,)
        )
        sync_night_from_events(cur, "var", {(star, n1)})  # cleared: stamped
    test_conn.commit()
    assert _reviews(test_conn, star) == [] and dirty() == [star]


# --------------------------------------------------------------------------
# refresh_derived: what a verdict can change, as the web role may write it
# --------------------------------------------------------------------------


def _combined(conn, obj_id: int, method: str, peak: float, *, fap=None, depth_snr=None) -> None:
    extra = None if depth_snr is None else f'{{"depth_snr": {depth_snr}}}'
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.periodogram (obj_id, scope, method, fmin, df, n, power, "
            "peak_period, peak_power, fap, extra, computed_at) VALUES "
            "(%s, 'combined', %s, 0.1, 0.01, 2, %s, %s, 0.9, %s, %s::jsonb, now())",
            (obj_id, method, [0.1, 0.9], peak, fap, extra),
        )


def test_refresh_derived_sets_class_and_period_but_not_the_data_summaries(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    _combined(test_conn, star, "BLS", 0.27, depth_snr=30.0)
    _combined(test_conn, star, "LS", 0.499, fap=1e-10)
    with test_conn.cursor() as cur:
        cur.execute(
            "UPDATE relphot.object SET period = 0.27, period_source = 'BLS', n_nights = 77 "
            "WHERE obj_id = %s", (star,),
        )
        cur.execute(
            "INSERT INTO relphot.user_night_review (obj_id, night_id, var_verdict) "
            "VALUES (%s, %s, 'CONFIRMED')", (star, n1),
        )
    test_conn.commit()
    refresh_derived(test_conn, [star])
    test_conn.commit()
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT class, class_source, period, period_source, n_nights FROM relphot.object "
            "WHERE obj_id = %s", (star,),
        )
        # the BLS peak needs is_exop; the variable's significant combined LS peak is the period
        assert cur.fetchone() == ("VAR", "manual", 0.499, "LS", 77)
    refresh_derived(test_conn, [])  # nothing to do


def test_refresh_period_leaves_a_manual_period_and_its_error_alone(test_conn) -> None:
    n1 = _night(test_conn, "n1")
    star = _star(test_conn, "A", [n1])
    auto = _star(test_conn, "B", [n1])
    for obj_id in (star, auto):
        _combined(test_conn, obj_id, "LS", 0.499, fap=1e-10)
    with test_conn.cursor() as cur:
        cur.execute(
            "UPDATE relphot.object SET is_var = true, period = 5.0, period_source = 'manual', "
            "period_err = 0.01, period_n_nights = 2 WHERE obj_id = %s", (star,),
        )
        cur.execute("UPDATE relphot.object SET is_var = true, period_err = 9 WHERE obj_id = %s",
                    (auto,))
    test_conn.commit()
    refresh_period(test_conn)  # every object
    test_conn.commit()
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT obj_id, period, period_source, period_err, period_n_nights "
            "FROM relphot.object ORDER BY obj_id"
        )
        assert cur.fetchall() == [(star, 5.0, "manual", 0.01, 2), (auto, 0.499, "LS", None, None)]
