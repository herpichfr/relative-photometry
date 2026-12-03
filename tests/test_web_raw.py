"""Tests for the raw-data inventory API of the web app (relphot.web.raw_api).

Needs RELPHOT_TEST_DSN plus RELPHOT_RO_PASSWORD (see tests/test_web.py); skipped with an explicit
reason when unavailable. The inventory rows are inserted directly, the way ``relphot db scan-raw``
leaves them.
"""

from __future__ import annotations

import os
import re

import psycopg
import pytest
from fastapi.testclient import TestClient

from relphot.db.connect import default_env_path, read_env_value, resolve_dsn
from relphot.db.schema import init_schema
from relphot.exceptions import ConfigError


def _test_dsn() -> str:
    try:
        return resolve_dsn(env_var="RELPHOT_TEST_DSN")
    except ConfigError as exc:
        pytest.skip(f"no RELPHOT_TEST_DSN available: {exc}")


def _role_dsn(owner_dsn: str, role: str, password_env_var: str) -> str:
    password = os.environ.get(password_env_var) or read_env_value(
        default_env_path(), password_env_var
    )
    if not password:
        pytest.skip(f"{password_env_var} not available to build a {role} DSN")
    return re.sub(r"//[^:]+:[^@]+@", f"//{role}:{password}@", owner_dsn)


@pytest.fixture
def test_conn():
    conn = psycopg.connect(_test_dsn())
    with conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS relphot CASCADE")
    conn.commit()
    init_schema(conn)
    yield conn
    conn.close()


def _insert_frame(cur, night: str, name: str, **cols) -> int:
    values = {
        "archive": "T80S", "night_label": night, "file_name": f"{name}.fits.fz", "stem": name,
        "raw_path": f"/raw/{night}/{name}.fits.fz", "frame_type": "science",
        "object": "MC0087", "filter": "R", "exptime": 90.0, "status": "reduced",
        "date_obs": f"2025-12-{night[-2:]}T01:00:00+00:00", **cols,
    }
    cur.execute(
        f"INSERT INTO relphot.raw_frame ({', '.join(values)}) "
        f"VALUES ({', '.join(f'%({k})s' for k in values)}) RETURNING raw_id",
        values,
    )
    return cur.fetchone()[0]


@pytest.fixture
def client(test_conn, monkeypatch):
    with test_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO relphot.night (telescope, night_date, label, n_frames, n_kept) "
            "VALUES ('T80S', '2025-12-04', '20251204', 2, 1) RETURNING night_id"
        )
        (night_id,) = cur.fetchone()
        cur.execute(
            "INSERT INTO relphot.raw_rule (archive, object, reason, note, source) "
            "VALUES ('T80S', 'MC0092', 'field_unusable', 'too sparse <b>x</b>', 'manual') "
            "RETURNING rule_id"
        )
        (rule_id,) = cur.fetchone()
        used = _insert_frame(cur, "20251204", "TOO-A", status="used", relphot_state="kept")
        _insert_frame(cur, "20251204", "TOO-B", status="dropped_relphot",
                      status_reason="quality_dropped", relphot_state="dropped")
        _insert_frame(cur, "20251204", "TOO-C", object="MC0092", status="excluded",
                      status_reason="field_unusable", rule_id=rule_id, status_note="too sparse")
        _insert_frame(cur, "20251204", "bias-1", frame_type="bias", object=None,
                      status="calibration")
        _insert_frame(cur, "20251205", "bias-2", frame_type="bias", object=None,
                      status="calibration", date_obs="2025-12-05T10:00:00+00:00")
        _insert_frame(cur, "20251205", "gone", present=False)
        _insert_frame(cur, "20251205", "OTHER", archive="ROBO43", object="WASP-4b", filter="V",
                      status="not_processed", status_reason="not_yet_processed")
        cur.execute(
            "INSERT INTO relphot.raw_header (raw_id, header) VALUES (%s, %s::jsonb)",
            (used, '{"OBJECT": "MC0087", "EXPTIME": 90.0, "NOTE": "<script>x</script>"}'),
        )
        cur.execute(
            "INSERT INTO relphot.frame (night_id, frame_index, file_name, kept, raw_id) "
            "VALUES (%s, 0, 'TOO-A_proc.fits', true, %s)",
            (night_id, used),
        )
    test_conn.commit()
    owner_dsn = _test_dsn()
    monkeypatch.setenv(
        "RELPHOT_WEB_RO_DSN", _role_dsn(owner_dsn, "relphot_ro", "RELPHOT_RO_PASSWORD")
    )
    monkeypatch.setenv(
        "RELPHOT_WEB_RW_DSN", _role_dsn(owner_dsn, "relphot_web", "RELPHOT_WEB_PASSWORD")
    )

    from relphot.web.app import app

    with TestClient(app) as test_client:
        test_client.used_raw_id = used
        test_client.night_id = night_id
        yield test_client


def test_facets(client) -> None:
    data = client.get("/api/raw/facets").json()
    assert data["available"] is True
    assert data["archives"] == ["ROBO43", "T80S"]
    assert data["objects"] == ["MC0087", "MC0092", "WASP-4b"]
    assert data["frame_types"] == ["bias", "science"]
    assert "excluded" in data["statuses"] and "field_unusable" in data["reasons"]


def test_nights_summary_counts_by_status(client) -> None:
    nights = client.get("/api/raw/nights").json()["nights"]
    by_key = {(n["archive"], n["night_label"]): n for n in nights}
    assert set(by_key) == {("T80S", "20251204"), ("ROBO43", "20251205")}  # bias-only night hidden
    n4 = by_key[("T80S", "20251204")]
    assert (n4["n_files"], n4["n_science"], n4["n_calibration"]) == (4, 3, 1)
    assert (n4["n_used"], n4["n_dropped_relphot"], n4["n_excluded"]) == (1, 1, 1)
    assert n4["objects"] == ["MC0087", "MC0092"]
    assert n4["night_id"] == client.night_id and n4["night_n_frames"] == 2
    assert by_key[("ROBO43", "20251205")]["n_not_processed"] == 1

    everything = client.get(
        "/api/raw/nights", params={"include_calibration_only": "true"}
    ).json()
    assert ("T80S", "20251205") in {(n["archive"], n["night_label"]) for n in everything["nights"]}


def test_nights_filters(client) -> None:
    def keys(**params) -> set[tuple[str, str]]:
        nights = client.get("/api/raw/nights", params=params).json()["nights"]
        return {(n["archive"], n["night_label"]) for n in nights}

    assert keys(archive="ROBO43") == {("ROBO43", "20251205")}
    assert keys(object="mc0092") == {("T80S", "20251204")}
    assert keys(status="not_processed") == {("ROBO43", "20251205")}
    assert keys(status=["excluded", "not_processed"]) == {
        ("T80S", "20251204"), ("ROBO43", "20251205")
    }
    assert keys(night_from="20251205") == {("ROBO43", "20251205")}
    assert keys(night_to="20251204") == {("T80S", "20251204")}


def test_frames_filter_sort_and_paginate(client) -> None:
    night = {"archive": "T80S", "night_label": "20251204"}
    data = client.get("/api/raw/frames", params=night).json()
    assert data["total"] == 4
    assert {f["file_name"] for f in data["frames"]} == {
        "TOO-A.fits.fz", "TOO-B.fits.fz", "TOO-C.fits.fz", "bias-1.fits.fz"
    }
    page = client.get(
        "/api/raw/frames",
        params={**night, "q": "TOO", "sort": "file_name", "order": "desc", "limit": 2, "offset": 1},
    ).json()
    assert page["total"] == 3
    assert [f["file_name"] for f in page["frames"]] == ["TOO-B.fits.fz", "TOO-A.fits.fz"]
    only = client.get("/api/raw/frames", params={"status": "excluded"}).json()
    assert [f["file_name"] for f in only["frames"]] == ["TOO-C.fits.fz"]
    assert only["frames"][0]["status_reason"] == "field_unusable"
    typed = client.get("/api/raw/frames", params={"frame_type": "bias"}).json()
    assert typed["total"] == 2
    by_name = client.get("/api/raw/frames", params={"q": "too-b"}).json()
    assert by_name["total"] == 1
    assert client.get("/api/raw/frames", params={"sort": "raw_path; DROP"}).status_code == 400


def test_frame_detail_has_header_link_and_rule(client) -> None:
    detail = client.get(f"/api/raw/frame/{client.used_raw_id}").json()
    assert detail["frame"]["status"] == "used"
    assert detail["header"]["OBJECT"] == "MC0087"
    assert detail["relphot_frame"]["night_id"] == client.night_id
    assert detail["relphot_frame"]["kept"] is True and detail["rule"] is None
    excluded = client.get("/api/raw/frames", params={"status": "excluded"}).json()["frames"][0]
    with_rule = client.get(f"/api/raw/frame/{excluded['raw_id']}").json()
    assert with_rule["rule"]["reason"] == "field_unusable" and with_rule["header"] is None
    assert client.get("/api/raw/frame/999999").status_code == 404


def test_csv_export_follows_the_filters(client) -> None:
    response = client.get("/api/raw/frames.csv", params={"status": "used"})
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.strip().splitlines()
    assert lines[0].startswith("raw_id,archive,night_label,file_name")
    assert len(lines) == 2 and "TOO-A.fits.fz" in lines[1]


def test_rules_endpoint_counts_frames(client) -> None:
    (rule,) = client.get("/api/raw/rules").json()["rules"]
    assert rule["reason"] == "field_unusable" and rule["n_frames"] == 1
    assert rule["note"] == "too sparse <b>x</b>"  # data, returned as is (the page uses textContent)


def test_the_inventory_api_is_read_only(client) -> None:
    for path in ("/api/raw/frames", "/api/raw/nights", "/api/raw/rules"):
        assert client.post(path, json={}).status_code == 405
        assert client.delete(path).status_code == 405


def test_schema_missing_gives_empty_results(client, test_conn) -> None:
    with test_conn.cursor() as cur:
        cur.execute("DROP VIEW relphot.raw_night_summary")
        cur.execute("ALTER TABLE relphot.frame DROP COLUMN raw_id")
        cur.execute(
            "DROP TABLE relphot.raw_header, relphot.raw_scan_dir, relphot.raw_frame, "
            "relphot.raw_rule"
        )
    test_conn.commit()

    assert client.get("/api/raw/nights").json()["nights"] == []
    assert "not available" in client.get("/api/raw/nights").json()["note"]
    frames = client.get("/api/raw/frames").json()
    assert frames["total"] == 0 and frames["frames"] == []
    assert client.get("/api/raw/rules").json()["rules"] == []
    assert client.get("/api/raw/facets").json()["available"] is False
    assert client.get("/api/raw/frames.csv").text == ""
    assert client.get("/api/raw/frame/1").status_code == 404
