"""Read-only API of the "Raw data" tab: the raw-data inventory (schema v17).

Every endpoint reads ``relphot.raw_frame`` / ``raw_header`` / ``raw_rule`` / ``raw_night_summary``
through the read-only connection; a database without those tables (not migrated to schema 17, or
never scanned) answers with an empty result and a note. The inventory is filled by
``relphot db scan-raw`` and ``relphot db raw-rule``; nothing here writes.
"""

from __future__ import annotations

import csv
import io
import math

import psycopg
from fastapi import APIRouter, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response

from relphot.web.db import get_ro_conn

router = APIRouter(prefix="/api/raw")

_NOT_AVAILABLE = "raw inventory not available (schema v17 / `relphot db scan-raw` not run)"

_FRAME_COLUMNS = (
    "raw_id, archive, night_label, file_name, frame_type, object, filter, exptime, date_obs, "
    "airmass, status, status_reason, status_note, proc_state, fail_stage, fail_step, "
    "astrom_state, astrom_rms_arcsec, relphot_state, relphot_reason, rule_id, product_path, "
    "present"
)
_SORTABLE = {
    "file_name", "date_obs", "frame_type", "object", "filter", "exptime", "airmass", "status",
    "night_label", "astrom_rms_arcsec",
}
_MAX_LIMIT = 1000
_CSV_LIMIT = 200000


def _sanitize(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {key: _sanitize(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(value) for value in obj]
    return obj


def _json(data, status_code: int = 200) -> JSONResponse:
    return JSONResponse(content=_sanitize(jsonable_encoder(data)), status_code=status_code)


def _rows(cur: psycopg.Cursor) -> list[dict]:
    cols = [d.name for d in cur.description]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def _has_inventory(conn: psycopg.Connection) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('relphot.raw_frame') IS NOT NULL")
        return bool(cur.fetchone()[0])


def _frame_filters(
    *,
    archive: str | None,
    night_label: str | None,
    night_from: str | None,
    night_to: str | None,
    frame_type: list[str] | None,
    object_name: str | None,
    status: list[str] | None,
    reason: str | None,
    q: str | None,
) -> tuple[str, dict]:
    clauses = ["present"]
    params: dict = {}
    if archive:
        clauses.append("archive = %(archive)s")
        params["archive"] = archive
    if night_label:
        clauses.append("night_label = %(night_label)s")
        params["night_label"] = night_label
    if night_from:
        clauses.append("night_label >= %(night_from)s")
        params["night_from"] = night_from
    if night_to:
        clauses.append("night_label <= %(night_to)s")
        params["night_to"] = night_to
    if frame_type:
        clauses.append("frame_type = ANY(%(frame_type)s)")
        params["frame_type"] = frame_type
    if object_name:
        clauses.append("object ILIKE %(object)s")
        params["object"] = f"%{object_name}%"
    if status:
        clauses.append("status = ANY(%(status)s)")
        params["status"] = status
    if reason:
        clauses.append("status_reason = %(reason)s")
        params["reason"] = reason
    if q:
        clauses.append("file_name ILIKE %(q)s")
        params["q"] = f"%{q}%"
    return " AND ".join(clauses), params


@router.get("/facets")
def raw_facets():
    """Values for the filter controls (archives, objects, filters, types, statuses, reasons)."""
    with get_ro_conn() as conn:
        if not _has_inventory(conn):
            return _json({"available": False, "note": _NOT_AVAILABLE})
        out: dict = {"available": True}
        with conn.cursor() as cur:
            for key, sql in (
                ("archives", "SELECT DISTINCT archive FROM relphot.raw_frame ORDER BY 1"),
                (
                    "objects",
                    "SELECT DISTINCT object FROM relphot.raw_frame "
                    "WHERE frame_type = 'science' AND object IS NOT NULL ORDER BY 1",
                ),
                (
                    "filters",
                    "SELECT DISTINCT filter FROM relphot.raw_frame WHERE filter IS NOT NULL "
                    "ORDER BY 1",
                ),
                ("frame_types", "SELECT DISTINCT frame_type FROM relphot.raw_frame ORDER BY 1"),
                ("statuses", "SELECT DISTINCT status FROM relphot.raw_frame ORDER BY 1"),
                (
                    "reasons",
                    "SELECT DISTINCT status_reason FROM relphot.raw_frame "
                    "WHERE status_reason IS NOT NULL ORDER BY 1",
                ),
            ):
                cur.execute(sql)
                out[key] = [row[0] for row in cur.fetchall()]
    return _json(out)


@router.get("/nights")
def raw_nights(
    archive: str | None = None,
    object: str | None = None,
    status: list[str] | None = Query(default=None),  # noqa: B008
    night_from: str | None = None,
    night_to: str | None = None,
    include_calibration_only: bool = False,
):
    """One row per (archive, night): file counts and the number of frames in each status."""
    with get_ro_conn() as conn:
        if not _has_inventory(conn):
            return _json({"nights": [], "note": _NOT_AVAILABLE})
        clauses = ["TRUE"]
        params: dict = {}
        if archive:
            clauses.append("s.archive = %(archive)s")
            params["archive"] = archive
        if object:
            clauses.append(
                "EXISTS (SELECT 1 FROM unnest(s.objects) o WHERE o ILIKE %(object)s)"
            )
            params["object"] = f"%{object}%"
        if status:
            clauses.append(
                "EXISTS (SELECT 1 FROM relphot.raw_frame f WHERE f.archive = s.archive "
                "AND f.night_label = s.night_label AND f.present AND f.status = ANY(%(status)s))"
            )
            params["status"] = status
        if night_from:
            clauses.append("s.night_label >= %(night_from)s")
            params["night_from"] = night_from
        if night_to:
            clauses.append("s.night_label <= %(night_to)s")
            params["night_to"] = night_to
        if not include_calibration_only:
            clauses.append("s.n_science > 0")
        with conn.cursor() as cur:
            cur.execute(
                "SELECT s.* FROM relphot.raw_night_summary s WHERE "
                + " AND ".join(clauses)
                + " ORDER BY s.night_label DESC, s.archive",
                params,
            )
            nights = _rows(cur)
    return _json({"nights": nights})


@router.get("/frames")
def raw_frames(
    archive: str | None = None,
    night_label: str | None = None,
    night_from: str | None = None,
    night_to: str | None = None,
    frame_type: list[str] | None = Query(default=None),  # noqa: B008
    object: str | None = None,
    status: list[str] | None = Query(default=None),  # noqa: B008
    reason: str | None = None,
    q: str | None = None,
    sort: str = "date_obs",
    order: str = "asc",
    limit: int = Query(default=200, ge=1, le=_MAX_LIMIT),
    offset: int = Query(default=0, ge=0),
):
    """Frames of the inventory (a night's drill-down, or any filter), paginated and sortable."""
    if sort not in _SORTABLE:
        raise HTTPException(status_code=400, detail=f"cannot sort by {sort!r}")
    direction = "DESC" if order.lower() == "desc" else "ASC"
    where, params = _frame_filters(
        archive=archive, night_label=night_label, night_from=night_from, night_to=night_to,
        frame_type=frame_type, object_name=object, status=status, reason=reason, q=q,
    )
    with get_ro_conn() as conn:
        if not _has_inventory(conn):
            return _json({"total": 0, "frames": [], "note": _NOT_AVAILABLE})
        with conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM relphot.raw_frame WHERE {where}", params)
            (total,) = cur.fetchone()
            cur.execute(
                f"SELECT {_FRAME_COLUMNS} FROM relphot.raw_frame WHERE {where} "
                f"ORDER BY {sort} {direction} NULLS LAST, raw_id LIMIT %(limit)s OFFSET %(offset)s",
                {**params, "limit": limit, "offset": offset},
            )
            frames = _rows(cur)
    return _json({"total": total, "frames": frames})


@router.get("/frames.csv")
def raw_frames_csv(
    archive: str | None = None,
    night_label: str | None = None,
    night_from: str | None = None,
    night_to: str | None = None,
    frame_type: list[str] | None = Query(default=None),  # noqa: B008
    object: str | None = None,
    status: list[str] | None = Query(default=None),  # noqa: B008
    reason: str | None = None,
    q: str | None = None,
):
    """The filtered frame list as CSV (at most 200000 rows)."""
    where, params = _frame_filters(
        archive=archive, night_label=night_label, night_from=night_from, night_to=night_to,
        frame_type=frame_type, object_name=object, status=status, reason=reason, q=q,
    )
    with get_ro_conn() as conn:
        if not _has_inventory(conn):
            return Response(content="", media_type="text/csv")
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {_FRAME_COLUMNS} FROM relphot.raw_frame WHERE {where} "
                f"ORDER BY archive, night_label, date_obs, raw_id LIMIT {_CSV_LIMIT}",
                params,
            )
            header = [d.name for d in cur.description]
            rows = cur.fetchall()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="raw_frames.csv"'},
    )


@router.get("/frame/{raw_id}")
def raw_frame(raw_id: int):
    """One raw frame: every column, the full FITS header and the linked relphot frame."""
    with get_ro_conn() as conn:
        if not _has_inventory(conn):
            raise HTTPException(status_code=404, detail=_NOT_AVAILABLE)
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM relphot.raw_frame WHERE raw_id = %s", (raw_id,))
            found = _rows(cur)
            if not found:
                raise HTTPException(status_code=404, detail=f"no raw frame {raw_id}")
            frame = found[0]
            cur.execute("SELECT header FROM relphot.raw_header WHERE raw_id = %s", (raw_id,))
            header = cur.fetchone()
            cur.execute(
                "SELECT f.frame_id, f.night_id, f.frame_index, f.kept, n.label "
                "FROM relphot.frame f JOIN relphot.night n ON n.night_id = f.night_id "
                "WHERE f.raw_id = %s",
                (raw_id,),
            )
            linked = _rows(cur)
            cur.execute(
                "SELECT rule_id, reason, note, source FROM relphot.raw_rule WHERE rule_id = %s",
                (frame["rule_id"],),
            )
            rule = _rows(cur)
    return _json(
        {
            "frame": frame,
            "header": header[0] if header else None,
            "relphot_frame": linked[0] if linked else None,
            "rule": rule[0] if rule else None,
        }
    )


@router.get("/rules")
def raw_rules():
    """The rules that explain excluded frames, each with the number of frames it covers."""
    with get_ro_conn() as conn:
        if not _has_inventory(conn):
            return _json({"rules": [], "note": _NOT_AVAILABLE})
        with conn.cursor() as cur:
            cur.execute(
                "SELECT r.rule_id, r.archive, r.night_label, r.object, r.frame_type, "
                "r.date_obs_from, r.date_obs_to, r.reason, r.note, r.source, r.active, "
                "(SELECT count(*) FROM relphot.raw_frame f "
                "WHERE f.rule_id = r.rule_id) AS n_frames "
                "FROM relphot.raw_rule r ORDER BY r.rule_id"
            )
            rules = _rows(cur)
    return _json({"rules": rules})
