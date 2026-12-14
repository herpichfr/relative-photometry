"""The advisory FLAGS path of an unguided night: migration 016, `relphot db load-night`, the web.

Needs RELPHOT_TEST_DSN (and the relphot_ro/relphot_web passwords for the API tests), like
tests/test_db_load_night.py and tests/test_web.py, whose fixtures it reuses.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from test_db_load_night import _SETTINGS, _write_night1, test_conn  # noqa: F401
from test_db_schema import _apply_up_to
from test_web import _test_dsn, client, ids  # noqa: F401

from relphot.db.load_night import load_night
from relphot.db.schema import current_version, init_schema, migration_files
from relphot.web.app import _advisory_note

HOT = 16
RELAX = {"enabled": True, "telescopes": ["ROBO43"], "unguided_drift_px": 300.0, "relax_bits": HOT,
         "active_bits": HOT, "measured_drift_px": 380.4}


def _make_unguided(root: Path) -> None:
    """Turn the written night1 into one relaxed by relphot: ref.npz records the relaxation and
    the light-curve table carries ``flag_advisory`` (bit 16 at frame 1 of every star)."""
    with np.load(root / "ref.npz", allow_pickle=False) as data:
        frame_kept = data["frame_kept"]
    np.savez(root / "ref.npz", frame_kept=frame_kept,
             config_json=json.dumps({"flag_relax": RELAX}))
    path = root / "lc" / "night_lc_lightcurves.parquet"
    df = pd.read_parquet(path)
    df["flag_advisory"] = np.where(df["frame"] == 1, HOT, 0).astype(np.int16)
    df.to_parquet(path)


def _stored(conn, night_id):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT sn.star_id, lc.frame_index, lc.flag_advisory FROM relphot.lightcurve lc "
            "JOIN relphot.star_night sn ON sn.obj_id = lc.obj_id AND sn.night_id = lc.night_id "
            "WHERE lc.night_id = %s ORDER BY sn.star_id",
            (night_id,),
        )
        rows = cur.fetchall()
        cur.execute("SELECT settings FROM relphot.night WHERE night_id = %s", (night_id,))
        (settings,) = cur.fetchone()
    return rows, settings


# ---------------------------------------------------------------- migration 016


def test_migration_016_adds_a_nullable_smallint_array_to_lightcurve(test_conn) -> None:  # noqa: F811
    assert max(v for v, _ in migration_files()) >= 16
    with test_conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS relphot CASCADE")
    test_conn.commit()
    _apply_up_to(test_conn, 15)
    assert current_version(test_conn) == 15
    with test_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.night "
            "(telescope, night_date, label, n_frames, n_kept, source_dir) "
            "VALUES ('ROBO43', '2025-09-09', '20250909', 1, 1, '/n') RETURNING night_id"
        )
        (night_id,) = cur.fetchone()
        cur.execute(
            "INSERT INTO relphot.object (name, ra, dec) VALUES ('O1', 1.0, 2.0) RETURNING obj_id"
        )
        (obj_id,) = cur.fetchone()
        cur.execute(
            "INSERT INTO relphot.star_night (obj_id, night_id, star_id) VALUES (%s, %s, 0)",
            (obj_id, night_id),
        )
        cur.execute(
            "INSERT INTO relphot.lightcurve (obj_id, night_id, frame_index, bjd_tdb, flux, "
            "flux_err, flux_raw) VALUES (%s, %s, '{0}', '{2460000.5}', '{1.0}', '{0.01}', '{1.0}')",
            (obj_id, night_id),
        )
    test_conn.commit()

    assert init_schema(test_conn) == [16, 17]
    with test_conn.cursor() as cur:
        cur.execute(
            "SELECT data_type, udt_name, is_nullable FROM information_schema.columns "
            "WHERE table_schema = 'relphot' AND table_name = 'lightcurve' "
            "AND column_name = 'flag_advisory'"
        )
        assert cur.fetchone() == ("ARRAY", "_int2", "YES")
        cur.execute("SELECT flag_advisory FROM relphot.lightcurve")
        assert cur.fetchone() == (None,)  # existing rows are untouched
    assert init_schema(test_conn) == []


# ---------------------------------------------------------------- load-night


def test_load_night_stores_the_advisory_epochs_and_the_night_note(test_conn, tmp_path) -> None:  # noqa: F811
    root = tmp_path / "ROBO43_reduced" / "20250909" / "relphot"
    _write_night1(root)
    _make_unguided(root)
    report = load_night(test_conn, root, settings=_SETTINGS, telescope="ROBO43")
    rows, settings = _stored(test_conn, report.night_id)
    assert len(rows) == 5
    for _star, frame_index, advisory in rows:
        assert frame_index == [0, 1, 2, 3]
        assert advisory == [0, HOT, 0, 0]
    assert settings["flag_relax"]["active_bits"] == HOT
    assert settings["flag_relax"]["measured_drift_px"] == 380.4
    assert settings["site"]["latitude_deg"] == -30.2  # the rest of the snapshot is kept


def test_load_night_without_relaxation_leaves_the_column_and_the_settings_alone(
    test_conn, tmp_path  # noqa: F811
) -> None:
    root = tmp_path / "T80S_reduced" / "20250101" / "relphot"
    _write_night1(root)
    report = load_night(test_conn, root, settings=_SETTINGS)
    rows, settings = _stored(test_conn, report.night_id)
    assert rows and all(advisory is None for _s, _f, advisory in rows)
    assert "flag_relax" not in settings

    # a relaxed night, reloaded from products made without the relaxation, loses the marks
    root2 = tmp_path / "ROBO43_reduced" / "20250909" / "relphot"
    _write_night1(root2)
    _make_unguided(root2)
    first = load_night(test_conn, root2, settings=_SETTINGS, telescope="ROBO43")
    assert _stored(test_conn, first.night_id)[0][0][2] == [0, HOT, 0, 0]
    shutil_root = tmp_path / "plain"
    _write_night1(shutil_root)
    for name in ("night.npz", "ref.npz"):
        (root2 / name).write_bytes((shutil_root / name).read_bytes())
    (root2 / "lc" / "night_lc_lightcurves.parquet").write_bytes(
        (shutil_root / "lc" / "night_lc_lightcurves.parquet").read_bytes()
    )
    again = load_night(test_conn, root2, settings=_SETTINGS, telescope="ROBO43")
    assert again.night_id == first.night_id
    rows, settings = _stored(test_conn, again.night_id)
    assert all(advisory is None for _s, _f, advisory in rows) and "flag_relax" not in settings


# ---------------------------------------------------------------- web


def test_advisory_note_text() -> None:
    relaxed = {"flag_relax": RELAX}
    assert _advisory_note("ROBO43", relaxed) == (
        "unguided ROBO43: hot-pixel proximity (PSF bit 16) accepted, advisory (frame drift 380 px)"
    )
    no_drift = {"flag_relax": {"active_bits": HOT}}
    assert _advisory_note("ROBO43", no_drift) == (
        "unguided ROBO43: hot-pixel proximity (PSF bit 16) accepted, advisory"
    )
    for settings in (None, {}, {"flag_relax": None}, {"flag_relax": {"active_bits": 0}}, "x"):
        assert _advisory_note("ROBO43", settings) is None


def test_lc_endpoint_returns_the_advisory_epochs_and_the_note(client) -> None:  # noqa: F811
    test_client, fx = client
    with psycopg.connect(_test_dsn()) as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE relphot.lightcurve SET flag_advisory = %s WHERE obj_id = %s AND night_id = %s",
            ([0, HOT, 0], fx["obj_var"], fx["night1"]),
        )
        cur.execute(
            "UPDATE relphot.night SET telescope = 'ROBO43', settings = %s::jsonb "
            "WHERE night_id = %s",
            (json.dumps({"flag_relax": RELAX}), fx["night1"]),
        )

    resp = test_client.get(f"/api/object/{fx['obj_var']}/lc", params={"night_id": fx["night1"]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["flag_advisory"] == [0, HOT, 0]
    assert data["advisory_note"] == (
        "unguided ROBO43: hot-pixel proximity (PSF bit 16) accepted, advisory (frame drift 380 px)"
    )
    # a night that was not relaxed: no marks, no note, the payload is otherwise as before
    resp = test_client.get(f"/api/object/{fx['obj_var']}/lc", params={"night_id": fx["night2"]})
    data = resp.json()
    assert data["flag_advisory"] == [0, 0, 0]
    assert data["advisory_note"] is None
    assert data["flux"] == [1.02, 1.0, 0.98]


# ---------------------------------------------------------------- static page


def test_page_draws_advisory_epochs_and_the_night_note() -> None:
    static = Path(__file__).resolve().parents[1] / "src" / "relphot" / "web" / "static"
    js = (static / "app.js").read_text()
    html = (static / "index.html").read_text()
    assert "function advisoryTrace(" in js and "lc.flag_advisory" in js
    assert 'symbol: "diamond-open"' in js and "advisory: ${what}" in js
    assert "if (advisory) traces.push(advisory);" in js
    assert '$("lc-advisory-note").textContent = lc.advisory_note || "";' in js
    # the combined curve has no advisory marks: its note is cleared
    assert re.search(
        r'function plotCombinedLc\(lc\) \{\n  \$\("lc-ratios-note"\)\.textContent = "";'
        r'\n  \$\("lc-advisory-note"\)\.textContent = "";',
        js,
    )
    assert 'id="lc-advisory-note"' in html
