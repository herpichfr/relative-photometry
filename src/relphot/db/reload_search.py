"""Replace one loaded night's unvetted search transit events and variable detections
(``relphot db reload-search``).

``relphot db load-night`` of an already-loaded night rebuilds everything of it (frames, star_night,
light curves, every ``origin = 'search'`` detection with new ids) and re-attaches a person's
status/notes by the event's centre time; an event the new search no longer finds becomes an orphan
review. After a change of the transit search that is more than needed and it moves vetted events.
:func:`reload_search_detections` only swaps the night's *unvetted* search transit events for the
ones in the night's current ``*_search_metrics.parquet`` (from a re-run ``relphot search``), and
likewise its unvetted ``kind = 'variable'`` detections for the stars with ``variability_candidate``
set:

- the night's frames, stars and light curves are not touched (the search does not change them), nor
  are its ``origin = 'user'`` detections, the multi-night tie rows and multi-night detections
  (``mn_run``) or any ``user_night_review`` row;
- a *vetted* event (:mod:`relphot.db.vetted`: a person's CONFIRMED / REJECTED status or notes, a
  RERUN event, a supersede link, any event of an object with a ``user_night_review`` row for the
  night) is kept as it is, same ``det_id``, shape, auto verdict: nothing is re-attached, nothing is
  orphaned;
- the unvetted events (and their ``transit_shape`` / ``transit_coincidence`` / ``transit_match``
  rows, and the repeated-event families they belong to) are deleted and the new candidate events
  are inserted for every star of the night that has a ``star_night`` row, except those of an object
  with a vetted event of this night that overlaps in time (``|tc - tc_vetted|`` within half the
  larger duration) or with a ``user_night_review`` row for the night;
- the night's unvetted ``origin = 'search'`` variable detections are deleted and a new one (built
  exactly as ``load-night`` builds it) is inserted for every star of the night that has a
  ``star_night`` row and ``variability_candidate`` set, except those of an object with a vetted
  variable detection of this night or with a ``user_night_review`` row for the night; a vetted
  variable detection is kept as it is, same ``det_id``. No other table refers to a variable
  detection (every foreign key to ``detection`` is ``ON DELETE CASCADE`` or ``SET NULL`` and
  concerns transit events), so the deletion is a plain ``DELETE``. The flags of the objects
  concerned (``is_var``, ``var_source``, period, amplitude) are recomputed by the refresh below: an
  object whose only automatic variable detection is gone loses its automatic ``is_var``; a
  person's choice (a ``user_night_review.var_verdict``, a CONFIRMED detection) stays. A metrics file
  without a ``variability_candidate`` column leaves the variable detections alone;
- the new events have no shape yet: run ``relphot db analyze --all --keep-vetted``.

A candidate star without a ``star_night`` row of the night (not stored when the night was loaded) is
skipped and counted; only a full ``load-night`` can add it. Everything is one transaction.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import psycopg

from relphot.config import Settings
from relphot.db.load_night import (
    _discover_lc_files,
    _infer_variable_catalog,
    _nan_to_none,
    _optional_col,
    _transit_detection_row,
    _transit_extra_cols,
    _variable_detection_row,
)
from relphot.db.refresh import refresh_objects
from relphot.db.scan_raw import link_night
from relphot.db.vetted import vetted_det_ids
from relphot.exceptions import NightLoadError

logger = logging.getLogger(__name__)

__all__ = ["ReloadSearchReport", "reload_search_detections"]


@dataclass(slots=True)
class ReloadSearchReport:
    """What one :func:`reload_search_detections` call did."""

    night_id: int
    label: str
    #: unvetted search transit events deleted / vetted ones left alone / new events inserted
    n_deleted: int
    n_vetted_kept: int
    n_inserted: int
    #: new candidates not inserted: the star's object has a review row for the night or a vetted
    #: event at that time, or the star has no ``star_night`` row
    n_skipped_vetted: int
    n_skipped_no_star: int
    #: the same five counts for the night's variable detections
    n_var_deleted: int
    n_var_vetted_kept: int
    n_var_inserted: int
    n_var_skipped_vetted: int
    n_var_skipped_no_star: int
    elapsed_s: float
    #: ``catalog_match`` rows upserted (known variables + known planets) and Gaia neighbour rows
    n_catalog_rows: int = 0
    n_gaia_rows: int = 0


def _upsert_catalog_and_gaia(cur, df_sm, star_to_obj) -> tuple[int, int, set[int]]:
    """Upsert ``catalog_match`` rows and set ``object.gaia_id`` / ``neighbour_sep_arcsec`` from the
    search metrics exactly as ``load-night`` does (a non-NULL value overwrites a differing stored
    one, a NULL one never clears it). Never deletes."""
    if "known_variable_name" not in df_sm.columns or "gaia_id" not in df_sm.columns:
        return 0, 0, set()

    catalog_rows = []
    gaia_rows = []
    for row in df_sm.itertuples(index=False):
        obj_id = star_to_obj.get(int(row.star_id))
        if obj_id is None:
            continue

        var_name = str(row.known_variable_name) if row.known_variable else ""
        if var_name:
            var_type = str(row.known_variable_type)
            catalog_rows.append(
                (
                    obj_id, _infer_variable_catalog(var_name), var_name,
                    var_type or None,
                    _nan_to_none(row.known_variable_period_days),
                    _optional_col(row, "known_variable_period_err_days"),
                )
            )
        planet_name = str(row.known_planet_name) if row.known_planet else ""
        if planet_name:
            catalog_rows.append(
                (
                    obj_id,
                    "TOI" if row.known_planet_is_toi else "NASA Exoplanet Archive",
                    planet_name, None,
                    _nan_to_none(row.known_planet_period_days),
                    _optional_col(row, "known_planet_period_err_days"),
                )
            )

        gaia_id = str(row.gaia_id) if row.gaia_id else ""
        sep = _nan_to_none(row.neighbour_sep_arcsec)
        if gaia_id or sep is not None:
            gaia_rows.append((obj_id, gaia_id or None, sep))

    if catalog_rows:
        cur.executemany(
            """
            INSERT INTO relphot.catalog_match
                (obj_id, catalog, name, type, period, period_err)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (obj_id, catalog, name) DO UPDATE SET
                type = EXCLUDED.type, period = EXCLUDED.period,
                period_err = EXCLUDED.period_err
            """,
            catalog_rows,
        )
    if gaia_rows:
        # ON COMMIT DROP ends the table with this transaction; DROP first in case an earlier
        # step of the same transaction already created it
        cur.execute("DROP TABLE IF EXISTS tmp_gaia")
        cur.execute(
            "CREATE TEMP TABLE tmp_gaia "
            "(obj_id bigint, gaia_id text, neighbour_sep_arcsec real) "
            "ON COMMIT DROP"
        )
        with cur.copy(
            "COPY tmp_gaia (obj_id, gaia_id, neighbour_sep_arcsec) FROM STDIN"
        ) as copy:
            for r in gaia_rows:
                copy.write_row(r)
        cur.execute(
            """
            UPDATE relphot.object o SET gaia_id = t.gaia_id
            FROM tmp_gaia t
            WHERE o.obj_id = t.obj_id AND t.gaia_id IS NOT NULL
                AND o.gaia_id IS DISTINCT FROM t.gaia_id
            """
        )
        cur.execute(
            """
            UPDATE relphot.object o SET neighbour_sep_arcsec = t.neighbour_sep_arcsec
            FROM tmp_gaia t
            WHERE o.obj_id = t.obj_id AND t.neighbour_sep_arcsec IS NOT NULL
                AND o.neighbour_sep_arcsec IS DISTINCT FROM t.neighbour_sep_arcsec
            """
        )
    return len(catalog_rows), len(gaia_rows), {row[0] for row in catalog_rows}


def reload_search_detections(
    conn: psycopg.Connection,
    night_dir: Path | str,
    *,
    lc_stem: str | None = None,
    settings: Settings | None = None,
) -> ReloadSearchReport:
    """Swap one loaded night's unvetted search transit events and variable detections for the
    current search metrics.

    ``night_dir`` is the night's ``relphot/`` directory exactly as given to ``load-night`` (the
    night is found by its resolved ``source_dir``); raises :class:`NightLoadError` when the night
    is not loaded or ``lc/<stem>_search_metrics.parquet`` is missing. Commits on success.
    """
    t0 = time.monotonic()
    settings = settings if settings is not None else Settings()
    night_dir = Path(night_dir).resolve()
    _, _, metrics_path = _discover_lc_files(night_dir, lc_stem)
    if metrics_path is None:
        msg = f"no *_search_metrics.parquet found under {night_dir / 'lc'}"
        raise NightLoadError(msg)
    df_sm = pd.read_parquet(metrics_path)

    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT night_id, label FROM relphot.night WHERE source_dir = %s",
                (str(night_dir),),
            )
            found = cur.fetchone()
            if found is None:
                msg = f"night {night_dir} is not loaded (use `relphot db load-night` first)"
                raise NightLoadError(msg)
            night_id, label = found

            cur.execute(
                "SELECT star_id, obj_id FROM relphot.star_night WHERE night_id = %s", (night_id,)
            )
            star_to_obj = dict(cur.fetchall())
            vetted = vetted_det_ids(cur, night_ids=[night_id])
            cur.execute(
                "SELECT obj_id FROM relphot.user_night_review WHERE night_id = %s", (night_id,)
            )
            reviewed_objs = {row[0] for row in cur.fetchall()}
            cur.execute(
                "SELECT det_id, obj_id, tc_bjd_tdb, duration_h FROM relphot.detection "
                "WHERE night_id = %s AND kind = 'transit' AND origin = 'search'",
                (night_id,),
            )
            search_events = cur.fetchall()
            doomed = [row[0] for row in search_events if row[0] not in vetted]
            doomed_set = set(doomed)
            kept: dict[int, list[tuple[float | None, float | None]]] = {}
            for det_id, obj_id, tc, dur in search_events:
                if det_id in vetted:
                    kept.setdefault(obj_id, []).append((tc, dur))

            # the repeated-event families with a deleted event go too (`db analyze` recomputes
            # them; the people's repeat_decision rows are not touched)
            cur.execute(
                "DELETE FROM relphot.repeat_family WHERE fam_id IN ("
                "SELECT m.fam_id FROM relphot.repeat_family_member m "
                "WHERE m.det_id = ANY(%s))",
                (doomed,),
            )
            cur.execute("DELETE FROM relphot.detection WHERE det_id = ANY(%s)", (doomed,))

            extra_cols = _transit_extra_cols(df_sm.columns)
            rows = []
            touched = {row[1] for row in search_events if row[0] in doomed_set}
            n_skipped_vetted = n_skipped_no_star = 0
            for row in df_sm[df_sm["transit_candidate"].astype(bool)].itertuples(index=False):
                obj_id = star_to_obj.get(int(row.star_id))
                if obj_id is None:
                    n_skipped_no_star += 1
                    continue
                tc = row.transit_tc_bjd_tdb
                dur = row.transit_duration_hours
                overlaps = any(
                    k_tc is not None and tc == tc
                    and abs(k_tc - tc) <= 0.5 * max(k_dur or 0.0, dur if dur == dur else 0.0) / 24.0
                    for k_tc, k_dur in kept.get(obj_id, [])
                )
                if obj_id in reviewed_objs or overlaps:
                    n_skipped_vetted += 1
                    continue
                rows.append(
                    _transit_detection_row(row, row._asdict(), obj_id, night_id, extra_cols)
                )
                touched.add(obj_id)
            if rows:
                with cur.copy(
                    "COPY relphot.detection "
                    "(obj_id, night_id, kind, snr, depth, tc_bjd_tdb, duration_h, tier, "
                    "flags, amplitude, excess, period, fap, extra, duration_lower_limit) "
                    "FROM STDIN"
                ) as copy:
                    for r in rows:
                        copy.write_row(r)

            # the night's variable detections: the same swap, unvetted search ones only
            n_var_deleted = n_var_vetted_kept = n_var_inserted = 0
            n_var_skipped_vetted = n_var_skipped_no_star = 0
            if "variability_candidate" in df_sm.columns:
                vetted_var = vetted_det_ids(cur, night_ids=[night_id], kind="variable")
                cur.execute(
                    "SELECT det_id, obj_id, origin FROM relphot.detection "
                    "WHERE night_id = %s AND kind = 'variable'",
                    (night_id,),
                )
                var_dets = cur.fetchall()
                doomed_var = [
                    d for d, _, origin in var_dets if origin == "search" and d not in vetted_var
                ]
                doomed_var_set = set(doomed_var)
                n_var_deleted = len(doomed_var)
                n_var_vetted_kept = sum(
                    1 for d, _, origin in var_dets if origin == "search" and d in vetted_var
                )
                kept_var_objs = {o for d, o, _ in var_dets if d in vetted_var}
                cur.execute("DELETE FROM relphot.detection WHERE det_id = ANY(%s)", (doomed_var,))
                touched.update(o for d, o, _ in var_dets if d in doomed_var_set)

                var_rows = []
                for row in df_sm[df_sm["variability_candidate"].astype(bool)].itertuples(
                    index=False
                ):
                    obj_id = star_to_obj.get(int(row.star_id))
                    if obj_id is None:
                        n_var_skipped_no_star += 1
                        continue
                    if obj_id in reviewed_objs or obj_id in kept_var_objs:
                        n_var_skipped_vetted += 1
                        continue
                    var_rows.append(_variable_detection_row(row, row._asdict(), obj_id, night_id))
                    touched.add(obj_id)
                n_var_inserted = len(var_rows)
                if var_rows:
                    with cur.copy(
                        "COPY relphot.detection "
                        "(obj_id, night_id, kind, snr, depth, tc_bjd_tdb, duration_h, tier, "
                        "flags, amplitude, excess, period, fap, extra, duration_lower_limit) "
                        "FROM STDIN"
                    ) as copy:
                        for r in var_rows:
                            copy.write_row(r)
            n_cat, n_gaia, cat_objs = _upsert_catalog_and_gaia(cur, df_sm, star_to_obj)
            touched.update(cat_objs)
            if touched:
                cur.execute(
                    "UPDATE relphot.object SET data_updated_at = now() WHERE obj_id = ANY(%s)",
                    (sorted(touched),),
                )
                refresh_objects(
                    conn, sorted(touched),
                    bls_min_snr=settings.db.bls_min_snr,
                    ls_fap_threshold=settings.db.ls_fap_threshold,
                    class_multinight_kinds=settings.db.class_multinight_kinds,
                )
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    link_night(conn, night_id)  # relphot.frame.raw_id; a no-op without the raw inventory

    report = ReloadSearchReport(
        night_id=night_id, label=label, n_deleted=len(doomed),
        n_vetted_kept=sum(1 for row in search_events if row[0] in vetted), n_inserted=len(rows),
        n_skipped_vetted=n_skipped_vetted, n_skipped_no_star=n_skipped_no_star,
        n_var_deleted=n_var_deleted, n_var_vetted_kept=n_var_vetted_kept,
        n_var_inserted=n_var_inserted, n_var_skipped_vetted=n_var_skipped_vetted,
        n_var_skipped_no_star=n_var_skipped_no_star,
        elapsed_s=time.monotonic() - t0,
        n_catalog_rows=n_cat, n_gaia_rows=n_gaia,
    )
    logger.info(
        "night %s (%d): %d unvetted search events replaced by %d, %d vetted kept, "
        "%d new skipped (vetted object), %d (no star_night)",
        label, night_id, report.n_deleted, report.n_inserted, report.n_vetted_kept,
        report.n_skipped_vetted, report.n_skipped_no_star,
    )
    logger.info(
        "night %s (%d): %d unvetted variable detections replaced by %d, %d vetted kept, "
        "%d new skipped (vetted object), %d (no star_night)",
        label, night_id, report.n_var_deleted, report.n_var_inserted, report.n_var_vetted_kept,
        report.n_var_skipped_vetted, report.n_var_skipped_no_star,
    )
    logger.info(
        "night %s (%d): %d catalogue matches upserted, %d Gaia neighbour rows",
        label, night_id, report.n_catalog_rows, report.n_gaia_rows,
    )
    return report
