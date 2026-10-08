"""The derived PERIOD of ``relphot.object`` rows, for the pipeline and for the web.

:func:`refresh_period` sets ``period``, ``period_source``, ``period_err`` and ``period_n_nights``
from the object's literature period, its best ``relphot.period_estimate``, its combined
periodograms and its per-night variable detections; see :mod:`relphot.db.refresh` for the
priority. :func:`relphot.db.refresh.refresh_objects` calls it after its main UPDATE.

:func:`refresh_derived` is :func:`relphot.objflags.refresh_flags` followed by
:func:`refresh_period`: everything a person's verdict can change on an object (``is_exop``,
``is_var``, their sources, ``class``, the review counters and the PERIOD, whose BLS and combined-LS
branches read the flags). The web calls it after every write that changes a flag, as the
``relphot_web`` role (UPDATE on exactly those columns): the rest of what ``refresh_objects`` writes
(night counts, mean magnitude, best-transit summary, catalogue summary) does not depend on a
verdict. Like :mod:`relphot.objflags` this module imports only the standard library, psycopg and
:mod:`relphot.config`, so the web can use it without importing ``relphot.db`` (which needs pandas).

A row whose ``period_source`` is ``'manual'`` is left exactly as it is, ``period_err`` and
``period_n_nights`` included (an adopted estimate keeps its error).

A night a person VAR-rejected is no evidence of the object's period: the best ``period_estimate``
is never one fitted on such a night (its ``night_ids`` hold it; the estimate is stale until
``relphot db analyze`` fits the other nights), and a rejected ``variable`` event's period does not
enter the median of the per-night periods.
"""

from __future__ import annotations

from collections.abc import Sequence

import psycopg

from relphot.config import DbSettings
from relphot.objflags import refresh_flags

__all__ = ["refresh_derived", "refresh_period"]

_PERIOD_SQL = """
WITH target AS (
    SELECT obj_id FROM relphot.object{target_filter}
),
var_period_med AS (
    SELECT d.obj_id, percentile_cont(0.5) WITHIN GROUP (ORDER BY d.period) AS median_period
    FROM relphot.detection d JOIN target t ON t.obj_id = d.obj_id
    WHERE d.kind = 'variable' AND d.period IS NOT NULL
        AND COALESCE(d.status, 'UNCONFIRMED') <> 'REJECTED'
    GROUP BY d.obj_id
),
planet_cm AS (
    SELECT DISTINCT ON (cm.obj_id) cm.obj_id, cm.name, cm.period, cm.period_err
    FROM relphot.catalog_match cm JOIN target t ON t.obj_id = cm.obj_id
    WHERE cm.catalog IN ('NASA Exoplanet Archive', 'TOI')
    ORDER BY cm.obj_id, cm.catalog
),
variable_cm AS (
    SELECT DISTINCT ON (cm.obj_id) cm.obj_id, cm.name, cm.type, cm.period, cm.period_err
    FROM relphot.catalog_match cm JOIN target t ON t.obj_id = cm.obj_id
    WHERE cm.catalog NOT IN ('NASA Exoplanet Archive', 'TOI')
    ORDER BY cm.obj_id, (cm.type IS NULL), cm.catalog
),
best_pe AS (
    SELECT DISTINCT ON (pe.obj_id) pe.obj_id, pe.period, pe.period_err, pe.n_nights, pe.fap
    FROM relphot.period_estimate pe JOIN target t ON t.obj_id = pe.obj_id
    WHERE pe.method = 'LS' AND pe.period IS NOT NULL
        AND pe.verify_status IS DISTINCT FROM 'long_period_needs_tie'
        AND NOT EXISTS (
            SELECT 1 FROM relphot.user_night_review r
            WHERE r.obj_id = pe.obj_id AND r.var_verdict = 'REJECTED'
                AND r.night_id = ANY(pe.night_ids)
        )
    ORDER BY pe.obj_id, pe.n_nights DESC, pe.computed_at DESC
),
bls_combined AS (
    SELECT p.obj_id, p.peak_period, (p.extra ->> 'depth_snr')::double precision AS depth_snr
    FROM relphot.periodogram p JOIN target t ON t.obj_id = p.obj_id
    WHERE p.scope = 'combined' AND p.method = 'BLS'
),
ls_combined AS (
    SELECT p.obj_id, p.peak_period, p.fap
    FROM relphot.periodogram p JOIN target t ON t.obj_id = p.obj_id
    WHERE p.scope = 'combined' AND p.method = 'LS'
)
UPDATE relphot.object o
SET
    period = COALESCE(
                 pc.period, vc.period,
                 CASE WHEN pe.fap <= %(ls_fap_threshold)s THEN pe.period END,
                 CASE WHEN o.is_exop AND bc.depth_snr >= %(bls_min_snr)s
                      THEN bc.peak_period END,
                 CASE WHEN o.is_var AND lc.fap <= %(ls_fap_threshold)s
                      THEN lc.peak_period END,
                 vpm.median_period
             ),
    period_source = CASE
                WHEN COALESCE(pc.period, vc.period) IS NOT NULL THEN 'catalog'
                WHEN pe.fap <= %(ls_fap_threshold)s THEN 'LS'
                WHEN o.is_exop AND bc.depth_snr >= %(bls_min_snr)s THEN 'BLS'
                WHEN o.is_var AND lc.fap <= %(ls_fap_threshold)s THEN 'LS'
                WHEN vpm.median_period IS NOT NULL THEN 'night-LS'
                ELSE NULL
            END,
    period_err = CASE
                WHEN pc.period IS NOT NULL THEN pc.period_err
                WHEN vc.period IS NOT NULL THEN vc.period_err
                WHEN pe.fap <= %(ls_fap_threshold)s THEN pe.period_err
                ELSE NULL
            END,
    period_n_nights = CASE WHEN COALESCE(pc.period, vc.period) IS NULL
                        AND pe.fap <= %(ls_fap_threshold)s
                    THEN pe.n_nights ELSE NULL END,
    updated_at = now()
FROM target tgt
LEFT JOIN var_period_med vpm ON vpm.obj_id = tgt.obj_id
LEFT JOIN planet_cm pc ON pc.obj_id = tgt.obj_id
LEFT JOIN variable_cm vc ON vc.obj_id = tgt.obj_id
LEFT JOIN best_pe pe ON pe.obj_id = tgt.obj_id
LEFT JOIN bls_combined bc ON bc.obj_id = tgt.obj_id
LEFT JOIN ls_combined lc ON lc.obj_id = tgt.obj_id
WHERE o.obj_id = tgt.obj_id AND o.period_source IS DISTINCT FROM 'manual'
"""


def refresh_period(
    conn: psycopg.Connection,
    obj_ids: Sequence[int] | None = None,
    *,
    bls_min_snr: float | None = None,
    ls_fap_threshold: float | None = None,
) -> None:
    """Recompute ``period`` / ``period_source`` / ``period_err`` / ``period_n_nights``.

    Reads ``is_exop`` / ``is_var``, so :func:`relphot.objflags.refresh_flags` runs first.
    ``obj_ids`` restricts it to those objects; ``None`` (the default) does every object. A manual
    period is not touched. ``bls_min_snr`` and ``ls_fap_threshold`` default to
    :class:`~relphot.config.DbSettings`'s own. Does not commit.
    """
    if bls_min_snr is None:
        bls_min_snr = DbSettings().bls_min_snr
    if ls_fap_threshold is None:
        ls_fap_threshold = DbSettings().ls_fap_threshold

    params: dict[str, object] = {
        "bls_min_snr": bls_min_snr, "ls_fap_threshold": ls_fap_threshold,
    }
    if obj_ids is None:
        sql = _PERIOD_SQL.format(target_filter="")
    else:
        obj_ids = list(obj_ids)
        if not obj_ids:
            return
        sql = _PERIOD_SQL.format(target_filter=" WHERE obj_id = ANY(%(obj_ids)s)")
        params["obj_ids"] = obj_ids
    with conn.cursor() as cur:
        cur.execute(sql, params)


def refresh_derived(conn: psycopg.Connection, obj_ids: Sequence[int]) -> None:
    """Flags, class, review counters and PERIOD of ``obj_ids`` after a person's verdict.

    :func:`relphot.objflags.refresh_flags` and then :func:`refresh_period`, with the thresholds of
    :class:`~relphot.config.DbSettings`: what :func:`relphot.db.refresh.refresh_objects` derives
    from verdicts, and nothing it derives from the data. Does not commit.
    """
    obj_ids = sorted({int(o) for o in obj_ids})
    if not obj_ids:
        return
    settings = DbSettings()
    refresh_flags(conn, obj_ids, class_multinight_kinds=settings.class_multinight_kinds)
    refresh_period(
        conn, obj_ids, bls_min_snr=settings.bls_min_snr,
        ls_fap_threshold=settings.ls_fap_threshold,
    )
