"""Tests (live test database, see tests/test_db_schema.py) for the ``KNOWN_VARIABLE`` rule of the
automatic verdict pass of relphot.db.coincidence: on the nights of the telescopes of
``db.auto_known_var_telescopes`` (T80S) a search transit event of a star a literature catalogue
lists as a variable of a disqualifying type is auto-rejected, unless the star is a known planet
host or its disqualifying types are all long-period-variable types."""

from __future__ import annotations

import psycopg
import pytest
from test_db_coincidence import T0, _detection, _event, _night, _object
from test_db_variability import _catalog

from relphot.config import DbSettings, SearchSettings
from relphot.db.coincidence import known_variable_reasons, update_auto_verdicts
from relphot.db.connect import resolve_dsn
from relphot.db.schema import init_schema
from relphot.db.vetted import vetted_det_ids
from relphot.exceptions import ConfigError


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


def _robo_night(conn, label: str = "20250102") -> int:
    """A night of another telescope (the ``_night`` helper makes a T80S one)."""
    night = _night(conn, label)
    with conn.cursor() as cur:
        cur.execute("UPDATE relphot.night SET telescope = 'ROBO43' WHERE night_id = %s", (night,))
    conn.commit()
    return night


def _star(
    conn, night: int, name: str, rows, *, status: str | None = None, depth: float = 0.01,
    origin: str = "search",
) -> tuple[int, int]:
    """An object with the catalogue rows ``(catalog, name, type[, sep])`` and one transit event
    on ``night``; returns (obj_id, det_id)."""
    obj = _object(conn, name)
    for catalog, cat_name, type_, *sep in rows:
        _catalog(conn, obj, catalog, cat_name, type_, sep=sep[0] if sep else 1.0)
    det = _event(conn, obj, night, T0 + 0.2, 2.0, depth, status=status, origin=origin)
    conn.commit()
    return obj, det


def _run(conn, night_ids, *args, **kwargs):
    report = update_auto_verdicts(conn, night_ids, *args, **kwargs)
    conn.commit()
    return report


def test_a_t80s_event_of_a_known_variable_is_auto_rejected_with_the_reason(test_conn) -> None:
    night = _night(test_conn)
    obj, det = _star(test_conn, night, "var", [("VSX", "V* XY Boo", "EA")])
    _plain_obj, plain = _star(test_conn, night, "plain", [])

    report = _run(test_conn, [night])

    # the person's status is never touched
    assert _detection(test_conn, det) == (None, "REJECTED", "known variable (T80S): V* XY Boo EA")
    assert _detection(test_conn, plain) == (None, None, None)
    assert (report.n_known_variable, report.n_rejected) == (1, 1)
    assert report.changed_obj_ids == [obj]


@pytest.mark.parametrize(
    "type_",
    ["EA", "EB|ECL", "RRAB|RR", "DCEP|CEP", "DSCT|GDOR|SXPHE", "E|ECL", "EW|ROT:", "CV",
     "DCEP|L|CEP|LPV", "RRAB|L|RR|LPV"],
)
def test_every_disqualifying_type_rejects(test_conn, type_) -> None:
    night = _night(test_conn)
    _obj, det = _star(test_conn, night, "var", [("Gaia DR3", "star", type_)])

    report = _run(test_conn, [night])

    assert _detection(test_conn, det)[1:] == ("REJECTED", f"known variable (T80S): star {type_}")
    assert report.n_known_variable == 1


def test_a_robo43_event_of_a_known_variable_is_not_rejected(test_conn) -> None:
    night = _robo_night(test_conn)
    _obj, det = _star(test_conn, night, "var", [("VSX", "V* XY Boo", "EA")])

    report = _run(test_conn, [night])

    assert _detection(test_conn, det) == (None, None, None)
    assert (report.n_known_variable, report.n_rejected, report.changed_obj_ids) == (0, 0, [])


@pytest.mark.parametrize("type_", ["ROT", "SOLAR_LIKE", "ROT|SOLAR_LIKE", "VAR", None])
def test_a_weak_class_does_not_count(test_conn, type_) -> None:
    night = _night(test_conn)
    _obj, det = _star(test_conn, night, "weak", [("Gaia DR3", "star", type_)])

    report = _run(test_conn, [night])

    assert _detection(test_conn, det) == (None, None, None)
    assert report.n_known_variable == 0


@pytest.mark.parametrize(
    "rows",
    [
        [("NASA Exoplanet Archive", "WASP-4 b", None), ("Gaia DR3", "WASP-4", "EA")],
        [("TOI", "TOI-1", "EB")],
        [("VSX", "V* a", "EA"), ("VSX", "V* a b", "EP")],
    ],
)
def test_a_known_planet_host_that_is_also_variable_is_not_rejected(test_conn, rows) -> None:
    night = _night(test_conn)
    _obj, det = _star(test_conn, night, "host", rows)

    report = _run(test_conn, [night])

    assert _detection(test_conn, det) == (None, None, None)
    assert report.n_known_variable == 0


@pytest.mark.parametrize(
    "type_",
    ["L|LPV", "SR|M|LPV", "SR:|LPV", "M:|LPV", "LPV", "SRA|LPV|SR", "SRS|L", "M", "YSO|SR"],
)
def test_a_long_period_variable_is_not_rejected(test_conn, type_) -> None:
    night = _night(test_conn)
    _obj, det = _star(test_conn, night, "lpv", [("Gaia DR3", "star", type_)])

    report = _run(test_conn, [night])

    assert _detection(test_conn, det) == (None, None, None)
    assert report.n_known_variable == 0


def test_several_long_period_rows_are_not_rejected(test_conn) -> None:
    night = _night(test_conn)
    _obj, det = _star(
        test_conn, night, "lpv", [("Gaia DR3", "g", "SR|M|LPV"), ("VSX", "v", "SR:")]
    )

    _run(test_conn, [night])

    assert _detection(test_conn, det) == (None, None, None)


def test_a_long_period_variable_that_is_also_an_eclipsing_binary_is_rejected(test_conn) -> None:
    night = _night(test_conn)
    _obj, det = _star(
        test_conn, night, "mixed", [("Gaia DR3", "gaia lpv", "SR|M|LPV"), ("VSX", "V* EB", "EB")]
    )

    report = _run(test_conn, [night])

    assert _detection(test_conn, det)[1:] == ("REJECTED", "known variable (T80S): V* EB EB")
    assert report.n_known_variable == 1


def test_the_reason_names_the_nearest_disqualifying_row(test_conn) -> None:
    night = _night(test_conn)
    _obj, det = _star(
        test_conn, night, "two",
        [
            ("Gaia DR3", "far", "EA", 1.5),
            ("VSX", "near", "RRAB|RR", 0.2),
            ("VSX", "weak", "ROT", 0.1),
        ],
    )

    _run(test_conn, [night])

    assert _detection(test_conn, det)[2] == "known variable (T80S): near RRAB|RR"


def test_a_vetted_event_is_untouched(test_conn) -> None:
    night = _night(test_conn)
    _obj, vetted = _star(test_conn, night, "vetted", [("VSX", "V* a", "EA")], status="CONFIRMED")
    _obj2, stale = _star(test_conn, night, "stale", [("VSX", "V* b", "EA")], status="REJECTED")
    _obj3, open_det = _star(test_conn, night, "open", [("VSX", "V* c", "EA")])
    with test_conn.cursor() as cur:
        cur.execute(
            "UPDATE relphot.detection SET auto_status = 'REJECTED', auto_reason = 'old reason' "
            "WHERE det_id = %s",
            (stale,),
        )
        skip = vetted_det_ids(cur, night_ids=[night])
    test_conn.commit()
    assert skip == {vetted, stale}

    report = _run(test_conn, [night], skip_det_ids=skip)

    assert _detection(test_conn, vetted) == ("CONFIRMED", None, None)
    assert _detection(test_conn, stale) == ("REJECTED", "REJECTED", "old reason")
    assert _detection(test_conn, open_det)[1:] == ("REJECTED", "known variable (T80S): V* c EA")
    assert report.n_known_variable == 1


def test_a_user_event_is_not_judged(test_conn) -> None:
    night = _night(test_conn)
    _obj, det = _star(test_conn, night, "user", [("VSX", "V* a", "EA")], origin="user")

    report = _run(test_conn, [night])

    assert _detection(test_conn, det) == (None, None, None)
    assert report.n_known_variable == 0


def test_an_empty_telescope_setting_switches_the_rule_off(test_conn) -> None:
    night = _night(test_conn)
    _obj, det = _star(test_conn, night, "var", [("VSX", "V* XY Boo", "EA")])
    settings = DbSettings(auto_known_var_telescopes=())

    report = _run(test_conn, [night], settings)

    assert _detection(test_conn, det) == (None, None, None)
    assert report.n_known_variable == 0
    with test_conn.cursor() as cur:
        assert known_variable_reasons(cur, night, (), settings) == {}


def test_the_telescope_setting_picks_the_nights_whatever_the_case(test_conn) -> None:
    t80s = _night(test_conn)
    robo = _robo_night(test_conn)
    _o1, det_t80s = _star(test_conn, t80s, "a", [("VSX", "V* a", "EA")])
    _o2, det_robo = _star(test_conn, robo, "b", [("VSX", "V* b", "EA")])

    _run(test_conn, [t80s, robo], DbSettings(auto_known_var_telescopes=("robo43",)))

    assert _detection(test_conn, det_t80s) == (None, None, None)
    assert _detection(test_conn, det_robo)[1:] == ("REJECTED", "known variable (ROBO43): V* b EA")


def test_the_lpv_types_and_the_disqualifying_types_are_settings(test_conn) -> None:
    night = _night(test_conn)
    _o1, lpv = _star(test_conn, night, "lpv", [("Gaia DR3", "l", "L|LPV")])
    _o2, rot = _star(test_conn, night, "rot", [("Gaia DR3", "r", "ROT")])
    _o3, ea = _star(test_conn, night, "ea", [("Gaia DR3", "e", "EA")])

    _run(test_conn, [night], DbSettings(auto_known_var_lpv_types=()))
    assert _detection(test_conn, lpv)[1:] == ("REJECTED", "known variable (T80S): l L|LPV")
    assert _detection(test_conn, rot) == (None, None, None)

    _run(test_conn, [night], search=SearchSettings(disqualifying_variable_types=("ROT",)))
    assert _detection(test_conn, lpv) == (None, None, None)
    assert _detection(test_conn, rot)[1:] == ("REJECTED", "known variable (T80S): r ROT")
    assert _detection(test_conn, ea) == (None, None, None)


def test_the_reason_is_unioned_with_another_rule_and_goes_when_the_rule_stops(test_conn) -> None:
    night = _night(test_conn)
    obj, det = _star(test_conn, night, "var", [("VSX", "V* a", "EA")], depth=5e-4)

    first = _run(test_conn, [night])
    assert _detection(test_conn, det)[2] == (
        "no dip: the fitted trapezoid depth is 5.0e-04 (< 1e-03); known variable (T80S): V* a EA"
    )
    assert first.changed_obj_ids == [obj]
    snapshot = _detection(test_conn, det)

    second = _run(test_conn, [night])
    assert second.changed_obj_ids == [] and _detection(test_conn, det) == snapshot

    with test_conn.cursor() as cur:
        cur.execute("DELETE FROM relphot.catalog_match WHERE obj_id = %s", (obj,))
    test_conn.commit()
    third = _run(test_conn, [night])
    assert _detection(test_conn, det)[2].startswith("no dip:")
    assert "known variable" not in _detection(test_conn, det)[2]
    assert third.n_known_variable == 0
