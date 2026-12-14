"""Scan the raw FITS archives into ``relphot.raw_frame`` (raw-data inventory, schema v17).

:func:`scan_raw` walks ``<archive raw_root>/<night>/`` for every configured archive and, per night:

1. lists the FITS files (``os.scandir``: name, size, mtime in one call; other extensions are only
   counted) and reads the header of every file that is new or whose (size, mtime) changed -- an
   unchanged file is never opened again (``force`` re-reads all);
2. upserts the physical and header columns of ``raw_frame`` (+ the full header in ``raw_header``);
   status and evidence columns are never touched by this step; vanished files get ``present=false``;
3. when the night's reduced directory changed (or a file is new), re-reads the pipeline evidence
   (:func:`relphot.db.raw_status.read_night_evidence`) and syncs the ``UNUSABLE.txt`` marker rule.

Afterwards the derived ``status`` of every scanned frame is recomputed (:func:`recompute_status`,
manual rules included) and ``relphot.frame.raw_id`` is linked (:func:`link_frames_to_raw`).
:func:`dry_run_scan` does the same in memory without any database. Header cost: about 10-60 ms per
file over NFS, ``workers`` threads in parallel.
"""

from __future__ import annotations

import logging
import os
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from relphot.db.raw_profiles import (
    ArchiveConfig,
    is_fits_name,
    normalise,
    read_header,
    stem_of,
)
from relphot.db.raw_rules import load_rules, sync_marker_rule
from relphot.db.raw_status import (
    EVIDENCE_COLUMNS,
    NightEvidence,
    Rule,
    derive_status,
    read_night_evidence,
    status_signature,
)

logger = logging.getLogger(__name__)

__all__ = [
    "LinkReport",
    "NightReport",
    "NightScan",
    "ScanReport",
    "collect_night",
    "dry_run_scan",
    "link_frames_to_raw",
    "link_night",
    "list_nights",
    "recompute_status",
    "renormalise",
    "scan_raw",
]

_CORE_COLUMNS = (
    "instrument", "frame_type", "object", "filter", "exptime", "date_obs", "mjd", "ra_deg",
    "dec_deg", "airmass", "ccd_temp", "naxis1", "naxis2",
)
_PHYSICAL_COLUMNS = (
    "raw_path", "size_bytes", "mtime", "telescope", "header_ok", "header_error", *_CORE_COLUMNS,
)

_UPSERT_FRAME = (
    "INSERT INTO relphot.raw_frame (archive, night_label, file_name, stem, "
    + ", ".join(_PHYSICAL_COLUMNS)
    + ", present, scanned_at) VALUES (%(archive)s, %(night_label)s, %(file_name)s, %(stem)s, "
    + ", ".join(f"%({c})s" for c in _PHYSICAL_COLUMNS)
    + ", true, now()) ON CONFLICT (archive, night_label, file_name) DO UPDATE SET "
    + ", ".join(f"{c} = EXCLUDED.{c}" for c in _PHYSICAL_COLUMNS)
    + ", stem = EXCLUDED.stem, present = true, scanned_at = now() RETURNING raw_id"
)

_UPDATE_EVIDENCE = (
    "UPDATE relphot.raw_frame SET "
    + ", ".join(f"{c} = %({c})s" for c in EVIDENCE_COLUMNS)
    + " WHERE archive = %(archive)s AND night_label = %(night_label)s AND stem = %(stem)s"
)
_RESET_EVIDENCE = (
    "UPDATE relphot.raw_frame SET "
    + ", ".join(f"{c} = NULL" for c in EVIDENCE_COLUMNS)
    + " WHERE archive = %s AND night_label = %s"
)


# --------------------------------------------------------------------------
# filesystem side (no database)
# --------------------------------------------------------------------------


@dataclass
class NightScan:
    """One raw night directory: the files to (re)write and the directory's facts."""

    archive: str
    night_label: str
    night_dir: Path
    rows: list[dict[str, Any]] = field(default_factory=list)  # new / changed files only
    present: set[str] = field(default_factory=set)  # every FITS file name on disk
    n_ignored: int = 0
    n_read: int = 0
    n_unchanged: int = 0
    dir_mtime: float | None = None
    reduced_dir: Path | None = None


def list_nights(config: ArchiveConfig, only: Iterable[str] | None = None) -> list[str]:
    """Night directory names of an archive's raw root (sorted); ``only`` keeps the listed ones."""
    if not config.raw_root.is_dir():
        return []
    names = sorted(e.name for e in os.scandir(config.raw_root) if e.is_dir())
    return [n for n in names if only is None or n in set(only)]


def _ms(timestamp: float) -> int:
    return round(timestamp * 1000)


def collect_night(
    config: ArchiveConfig,
    night_label: str,
    existing: Mapping[str, tuple[int, int]] | None = None,
    *,
    force: bool = False,
    workers: int = 8,
    reader: Callable[[Path], dict[str, Any]] | None = None,
) -> NightScan:
    """List a night directory and read the headers of its new or changed files.

    ``existing`` maps file name -> (size_bytes, mtime in ms) of the rows already in the database;
    a file matching it is not opened (unless ``force``). A file whose header cannot be read still
    becomes a row (``header_ok = False``, ``header_error`` set, frame type from its file name).
    """
    night_dir = config.raw_root / night_label
    reduced = None if config.reduced_root is None else config.reduced_root / night_label
    scan = NightScan(
        archive=config.archive,
        night_label=night_label,
        night_dir=night_dir,
        reduced_dir=reduced if reduced is not None and reduced.is_dir() else None,
    )
    scan.dir_mtime = night_dir.stat().st_mtime
    known = existing or {}
    todo: list[tuple[str, int, float]] = []
    for entry in sorted(os.scandir(night_dir), key=lambda e: e.name):
        if not entry.is_file() or not is_fits_name(entry.name):
            scan.n_ignored += 1
            continue
        stat = entry.stat()
        scan.present.add(entry.name)
        if not force and known.get(entry.name) == (stat.st_size, _ms(stat.st_mtime)):
            scan.n_unchanged += 1
            continue
        todo.append((entry.name, stat.st_size, stat.st_mtime))

    read = reader or read_header

    def one(item: tuple[str, int, float]) -> tuple[dict[str, Any] | None, str | None]:
        try:
            return read(night_dir / item[0]), None
        except Exception as exc:  # any unreadable file becomes a row, not a crash
            return None, f"{type(exc).__name__}: {exc}"[:500]

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, todo))
    scan.n_read = len(todo)
    for (name, size, mtime), (header, error) in zip(todo, results, strict=True):
        core = normalise(header or {}, name, config.profile)
        scan.rows.append(
            {
                "archive": config.archive,
                "night_label": night_label,
                "file_name": name,
                "stem": stem_of(name),
                "raw_path": str(night_dir / name),
                "size_bytes": size,
                "mtime": datetime.fromtimestamp(_ms(mtime) / 1000.0, UTC),
                "telescope": config.telescope,
                "header_ok": header is not None,
                "header_error": error,
                "header": header,
                **core,
            }
        )
    return scan


# --------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------


@dataclass
class NightReport:
    archive: str
    night_label: str
    n_files: int
    n_new: int = 0
    n_changed: int = 0
    n_vanished: int = 0
    n_read: int = 0
    evidence_read: bool = False
    has_reduced_dir: bool = False
    marker: str | None = None
    statuses: dict[str, int] = field(default_factory=dict)


@dataclass
class LinkReport:
    linked: int = 0
    unlinked: int = 0
    examples: list[str] = field(default_factory=list)


@dataclass
class ScanReport:
    nights: list[NightReport] = field(default_factory=list)
    n_status_changed: int = 0
    link: LinkReport | None = None


# --------------------------------------------------------------------------
# status recomputation
# --------------------------------------------------------------------------

_STATUS_INPUT = (
    "r.raw_id, r.archive, r.night_label, r.frame_type, r.object, r.date_obs, r.header_ok, "
    "r.header_error, r.proc_state, r.fail_stage, r.fail_step, r.fail_message, r.astrom_state, "
    "r.phot_state, r.integrity_state, r.relphot_state, r.relphot_reason, r.status, "
    "r.status_reason, r.status_note, r.rule_id, (d.reduced_dir IS NOT NULL) AS has_reduced"
)


def recompute_status(
    conn: psycopg.Connection,
    archive: str | None = None,
    night_label: str | None = None,
    *,
    rules: Sequence[Rule] | None = None,
) -> int:
    """Recompute ``status`` / ``status_reason`` / ``status_note`` / ``rule_id`` of the present
    frames (all, one archive, or one night) from their evidence and the active rules. Only changed
    rows are written; commits. Returns the number of rows changed."""
    active = list(rules) if rules is not None else load_rules(conn)
    where = "WHERE r.present"
    params: list[Any] = []
    if archive is not None:
        where += " AND r.archive = %s"
        params.append(archive)
    if night_label is not None:
        where += " AND r.night_label = %s"
        params.append(night_label)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {_STATUS_INPUT} FROM relphot.raw_frame r "
            "LEFT JOIN relphot.raw_scan_dir d "
            "ON d.archive = r.archive AND d.night_label = r.night_label "
            f"{where}",
            params,
        )
        cols = [c.name for c in cur.description]
        rows = [dict(zip(cols, values, strict=True)) for values in cur.fetchall()]
    science_nights = {
        (r["archive"], r["night_label"]) for r in rows if r["frame_type"] == "science"
    }
    changes = []
    for row in rows:
        key = (row["archive"], row["night_label"])
        result = derive_status(
            row, active, night_has_science=key in science_nights,
            night_has_reduced_dir=bool(row["has_reduced"]),
        )
        new = (result.status, result.reason, result.note, result.rule_id)
        if new != (row["status"], row["status_reason"], row["status_note"], row["rule_id"]):
            changes.append((*new, row["raw_id"]))
    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE relphot.raw_frame SET status = %s, status_reason = %s, status_note = %s, "
            "rule_id = %s WHERE raw_id = %s",
            changes,
        )
    conn.commit()
    return len(changes)


# --------------------------------------------------------------------------
# linking relphot.frame -> raw_frame
# --------------------------------------------------------------------------

_SCOPE = (
    "(%(nid)s::int IS NULL OR (r.archive, r.night_label) IN "
    "(SELECT n2.telescope, n2.label FROM relphot.night n2 WHERE n2.night_id = %(nid)s))"
)


def link_frames_to_raw(
    conn: psycopg.Connection, night_id: int | None = None, *, recompute: bool = True
) -> LinkReport:
    """Set ``relphot.frame.raw_id`` (night -> archive/label, ``<stem>_proc.fits`` -> raw stem),
    copy each linked frame's kept/dropped verdict to ``raw_frame.relphot_state`` (a reduced,
    astrometry-solved science frame of a loaded night that has no ``relphot.frame`` row was dropped
    by relphot before the load), and recompute the statuses. A no-op when the raw inventory tables
    do not exist. ``night_id`` limits the work to one night. Commits."""
    report = LinkReport()
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('relphot.raw_frame') IS NOT NULL")
        if not cur.fetchone()[0]:
            return report
        params = {"nid": night_id}
        cur.execute(
            "UPDATE relphot.frame f SET raw_id = r.raw_id "
            "FROM relphot.night n JOIN relphot.raw_frame r "
            "ON r.archive = n.telescope AND r.night_label = n.label "
            "WHERE f.night_id = n.night_id "
            "AND r.stem = regexp_replace(f.file_name, '_proc\\.fits$', '') "
            "AND f.raw_id IS DISTINCT FROM r.raw_id "
            "AND (%(nid)s::int IS NULL OR n.night_id = %(nid)s)",
            params,
        )
        cur.execute(
            "UPDATE relphot.raw_frame r SET relphot_state = "
            "CASE WHEN f.kept THEN 'kept' ELSE 'dropped' END "
            "FROM relphot.frame f WHERE f.raw_id = r.raw_id AND " + _SCOPE + " "
            "AND r.relphot_state IS DISTINCT FROM CASE WHEN f.kept THEN 'kept' ELSE 'dropped' END",
            params,
        )
        cur.execute(
            "UPDATE relphot.raw_frame r SET relphot_state = 'not_loaded' "
            "WHERE r.relphot_state <> 'not_loaded' AND " + _SCOPE + " "
            "AND NOT EXISTS (SELECT 1 FROM relphot.frame f WHERE f.raw_id = r.raw_id)",
            params,
        )
        cur.execute(
            "UPDATE relphot.raw_frame r SET relphot_state = 'dropped', "
            "relphot_reason = COALESCE(r.relphot_reason, 'not_in_relphot_frames') "
            "WHERE r.present AND r.frame_type = 'science' AND r.astrom_state = 'solved' "
            "AND r.proc_state IN ('reduced', 'reduced_degraded') AND " + _SCOPE + " "
            "AND EXISTS (SELECT 1 FROM relphot.night n3 "
            "WHERE n3.telescope = r.archive AND n3.label = r.night_label) "
            "AND NOT EXISTS (SELECT 1 FROM relphot.frame f WHERE f.raw_id = r.raw_id)",
            params,
        )
        scope_f = "(%(nid)s::int IS NULL OR f.night_id = %(nid)s)"
        cur.execute(
            "SELECT count(*) FILTER (WHERE f.raw_id IS NOT NULL), "
            "count(*) FILTER (WHERE f.raw_id IS NULL) FROM relphot.frame f WHERE " + scope_f,
            params,
        )
        report.linked, report.unlinked = cur.fetchone()
        cur.execute(
            "SELECT n.label || '/' || f.file_name FROM relphot.frame f "
            "JOIN relphot.night n ON n.night_id = f.night_id "
            "WHERE f.raw_id IS NULL AND " + scope_f + " ORDER BY f.frame_id LIMIT 5",
            params,
        )
        report.examples = [row[0] for row in cur.fetchall()]
        scope_night = None
        if night_id is not None:
            cur.execute(
                "SELECT telescope, label FROM relphot.night WHERE night_id = %s", (night_id,)
            )
            scope_night = cur.fetchone()
    conn.commit()
    if recompute:
        if scope_night is not None:
            recompute_status(conn, scope_night[0], scope_night[1])
        elif night_id is None:
            recompute_status(conn)
    return report


def link_night(conn: psycopg.Connection, night_id: int) -> LinkReport | None:
    """:func:`link_frames_to_raw` for one just-loaded night, for the loaders: a failure (e.g. a
    database not yet migrated to schema 17) is logged, never raised, and rolled back."""
    try:
        return link_frames_to_raw(conn, night_id)
    except psycopg.Error:
        conn.rollback()
        logger.warning("could not link night %s to the raw inventory", night_id, exc_info=True)
        return None


# --------------------------------------------------------------------------
# database scan
# --------------------------------------------------------------------------


def _existing_files(
    conn: psycopg.Connection, archive: str, night_label: str
) -> dict[str, tuple[int, int]]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT file_name, size_bytes, round(extract(epoch FROM mtime) * 1000)::bigint "
            "FROM relphot.raw_frame WHERE archive = %s AND night_label = %s AND present",
            (archive, night_label),
        )
        return {name: (size, ms) for name, size, ms in cur.fetchall()}


def _persist_night(
    conn: psycopg.Connection,
    scan: NightScan,
    *,
    reread_evidence: bool,
    stored_signature: float | None,
    evidence: NightEvidence | None,
) -> None:
    with conn.cursor() as cur:
        for row in scan.rows:
            header = row.pop("header")
            cur.execute(_UPSERT_FRAME, row)
            (raw_id,) = cur.fetchone()
            if header is not None:
                cur.execute(
                    "INSERT INTO relphot.raw_header (raw_id, header) VALUES (%s, %s) "
                    "ON CONFLICT (raw_id) DO UPDATE SET header = EXCLUDED.header",
                    (raw_id, Jsonb(header)),
                )
        cur.execute(
            "UPDATE relphot.raw_frame SET present = false "
            "WHERE archive = %s AND night_label = %s AND present AND file_name <> ALL(%s)",
            (scan.archive, scan.night_label, sorted(scan.present)),
        )
        signature = evidence.signature if evidence is not None else stored_signature
        cur.execute(
            "INSERT INTO relphot.raw_scan_dir (archive, night_label, dir_path, n_files, n_ignored, "
            "dir_mtime, scanned_at, reduced_dir, status_mtime) "
            "VALUES (%s, %s, %s, %s, %s, %s, now(), %s, %s) "
            "ON CONFLICT (archive, night_label) DO UPDATE SET dir_path = EXCLUDED.dir_path, "
            "n_files = EXCLUDED.n_files, n_ignored = EXCLUDED.n_ignored, "
            "dir_mtime = EXCLUDED.dir_mtime, scanned_at = now(), "
            "reduced_dir = EXCLUDED.reduced_dir, status_mtime = EXCLUDED.status_mtime",
            (
                scan.archive, scan.night_label, str(scan.night_dir), len(scan.present),
                scan.n_ignored,
                None if scan.dir_mtime is None else datetime.fromtimestamp(scan.dir_mtime, UTC),
                None if scan.reduced_dir is None else str(scan.reduced_dir), signature,
            ),
        )
        if reread_evidence and evidence is not None:
            cur.execute(_RESET_EVIDENCE, (scan.archive, scan.night_label))
            cur.executemany(
                _UPDATE_EVIDENCE,
                [
                    {"archive": scan.archive, "night_label": scan.night_label, "stem": stem, **ev}
                    for stem, ev in evidence.frames.items()
                ],
            )
            cur.execute(
                "UPDATE relphot.raw_frame SET calib_for = array_remove(calib_for, %s) "
                "WHERE archive = %s AND %s = ANY(calib_for)",
                (scan.night_label, scan.archive, scan.night_label),
            )
            cur.executemany(
                "UPDATE relphot.raw_frame SET "
                "calib_for = array_append(COALESCE(calib_for, '{}'), %(user)s) "
                "WHERE archive = %(archive)s AND night_label = %(night)s AND stem = %(stem)s "
                "AND frame_type <> 'science' "
                "AND NOT (%(user)s = ANY(COALESCE(calib_for, '{}')))",
                [
                    {"user": scan.night_label, "archive": scan.archive, "night": n, "stem": s}
                    for n, s in sorted(set(evidence.calib_inputs))
                ],
            )
            sync_marker_rule(conn, scan.archive, scan.night_label, evidence.marker_note)
    conn.commit()


def scan_raw(
    conn: psycopg.Connection,
    archives: Sequence[ArchiveConfig],
    *,
    nights: Sequence[str] | None = None,
    force: bool = False,
    workers: int = 8,
    link: bool = True,
    reader: Callable[[Path], dict[str, Any]] | None = None,
) -> ScanReport:
    """Scan the archives into the database (see the module docstring). Idempotent; a second scan
    reads no unchanged file. ``nights`` limits the scan to the listed night directories."""
    report = ScanReport()
    for config in archives:
        for night_label in list_nights(config, nights):
            existing = _existing_files(conn, config.archive, night_label)
            scan = collect_night(
                config, night_label, existing, force=force, workers=workers, reader=reader
            )
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status_mtime FROM relphot.raw_scan_dir "
                    "WHERE archive = %s AND night_label = %s",
                    (config.archive, night_label),
                )
                found = cur.fetchone()
            stored = found[0] if found else None
            n_new = sum(1 for r in scan.rows if r["file_name"] not in existing)
            signature = status_signature(scan.reduced_dir, night_label)
            reread = force or n_new > 0 or found is None or signature != stored
            evidence = read_night_evidence(scan.reduced_dir, night_label) if reread else None
            vanished = sorted(set(existing) - scan.present)
            _persist_night(
                conn, scan, reread_evidence=reread, stored_signature=stored, evidence=evidence
            )
            report.nights.append(
                NightReport(
                    archive=config.archive, night_label=night_label, n_files=len(scan.present),
                    n_new=n_new, n_changed=len(scan.rows) - n_new, n_vanished=len(vanished),
                    n_read=scan.n_read, evidence_read=reread,
                    has_reduced_dir=scan.reduced_dir is not None,
                    marker=None if evidence is None else evidence.marker_note,
                )
            )
        if nights is None:
            report.n_status_changed += recompute_status(conn, config.archive)
        else:
            for night_label in list_nights(config, nights):
                report.n_status_changed += recompute_status(conn, config.archive, night_label)
    if link:
        report.link = link_frames_to_raw(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT archive, night_label, status, count(*) FROM relphot.raw_frame "
            "WHERE present GROUP BY 1, 2, 3"
        )
        counts: dict[tuple[str, str], dict[str, int]] = {}
        for archive, night_label, status, n in cur.fetchall():
            counts.setdefault((archive, night_label), {})[status] = n
    for night in report.nights:
        night.statuses = counts.get((night.archive, night.night_label), {})
    return report


def renormalise(conn: psycopg.Connection, archives: Sequence[ArchiveConfig]) -> int:
    """Re-derive the core columns of every frame from its stored header (no raw file is read),
    e.g. after correcting a :class:`~relphot.db.raw_profiles.RawProfile`. Commits; returns the
    number of frames processed."""
    n = 0
    for config in archives:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT r.raw_id, r.file_name, h.header FROM relphot.raw_frame r "
                "JOIN relphot.raw_header h USING (raw_id) WHERE r.archive = %s",
                (config.archive,),
            )
            found = cur.fetchall()
        updates = []
        for raw_id, file_name, header in found:
            core = normalise(header, file_name, config.profile)
            updates.append((*(core[c] for c in _CORE_COLUMNS), raw_id))
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE relphot.raw_frame SET "
                + ", ".join(f"{c} = %s" for c in _CORE_COLUMNS)
                + " WHERE raw_id = %s",
                updates,
            )
        n += len(updates)
        conn.commit()
        recompute_status(conn, config.archive)
    return n


# --------------------------------------------------------------------------
# dry run (no database)
# --------------------------------------------------------------------------


def dry_run_scan(
    archives: Sequence[ArchiveConfig],
    *,
    nights: Sequence[str] | None = None,
    workers: int = 8,
    reader: Callable[[Path], dict[str, Any]] | None = None,
) -> list[NightReport]:
    """The scan without a database: every header is read, evidence and ``UNUSABLE.txt`` markers are
    applied, no manual rules and no relphot link (so nothing is ``used``). Returns one report per
    night with the status counts."""
    reports = []
    for config in archives:
        for night_label in list_nights(config, nights):
            scan = collect_night(config, night_label, None, force=True, workers=workers,
                                 reader=reader)
            evidence = read_night_evidence(scan.reduced_dir, night_label)
            rules = []
            if evidence.marker_note is not None:
                rules.append(
                    Rule(
                        rule_id=None, archive=config.archive, night_label=night_label,
                        frame_type="science", reason="night_unusable", note=evidence.marker_note,
                        source="marker",
                    )
                )
            night_has_science = any(r["frame_type"] == "science" for r in scan.rows)
            counts: Counter[str] = Counter()
            for row in scan.rows:
                item = dict.fromkeys(EVIDENCE_COLUMNS)
                item.update(evidence.frames.get(row["stem"], {}))
                item["relphot_state"] = "not_loaded"
                result = derive_status(
                    {**row, **item}, rules, night_has_science=night_has_science,
                    night_has_reduced_dir=scan.reduced_dir is not None,
                )
                counts[result.status] += 1
            reports.append(
                NightReport(
                    archive=config.archive, night_label=night_label, n_files=len(scan.present),
                    n_new=len(scan.rows), n_read=scan.n_read, evidence_read=True,
                    has_reduced_dir=scan.reduced_dir is not None, marker=evidence.marker_note,
                    statuses=dict(counts),
                )
            )
    return reports
