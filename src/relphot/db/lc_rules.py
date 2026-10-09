"""Light-curve rules of the automatic verdict pass (``relphot db analyze``): ``PSF_SYSTEMATIC``
and ``DATA_GAP``.

Both write, like the rules of :mod:`relphot.db.coincidence` (which runs them and unions their
reasons), only ``detection.auto_status`` / ``auto_reason`` of the per-night search transit
events (``origin = 'search'``); a person's ``status`` always wins and a vetted event is not
judged. They only read the database. Each rule is judged per night, from the event's own search
window (``detection.tc_bjd_tdb`` +- ``duration_h`` / 2) and the object's light curve, so a
converged trapezoid fit is not needed.

``PSF_SYSTEMATIC``: the light curve follows the per-frame PSF width. On a forced-PSF night the
flux of blended or extended stars tracks the PSF model's FWHM (``psf_fwhm`` of
``<night dir>/psf/psf_faint_zp.csv``, one row per frame, found next to the frame files of the
``relphot.frame`` rows by frame stem), and a swing of that width makes many stars dip together.
An event is rejected when, over the epochs that have a PSF width (at least
``auto_psf_min_epochs``),

- the Pearson correlation of the whole light curve with ``psf_fwhm`` is at least
  ``auto_psf_corr_min`` in absolute value, or
- fewer than ``auto_psf_retained_max`` of the dip's delta chi2 survive a regression on the width:
  with ``box`` the indicator of the search window, the delta chi2 of ``box`` on top of a constant
  (error-weighted) is compared with that of ``box`` on top of a constant and ``psf_fwhm``.

A night without the CSV, or with it for none of the frames, is not judged (no reject); so is an
event with fewer than two epochs in its window or three outside it (the second test only; the
correlation test needs only the epochs). Off with ``auto_psf_enabled = false``.

``DATA_GAP``: the dip is not observed on one side of a gap in the night's data. A gap is a pause
between two consecutive kept frames longer than both ``auto_gap_cadences`` median cadences and
``auto_gap_min_minutes``. An event whose search window overlaps a gap is rejected when fewer than
``auto_gap_min_side_epochs`` epochs of the window lie before the gap or after it: its ingress, its
egress or its whole window falls in the gap, so the timing and one side of the dip are
unconstrained (the search places boxes freely, also in a gap). A dip sampled on both sides of a
gap (a long event with the gap in the middle, or an edge just beside the gap) is kept. Off with
``auto_gap_enabled = false``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from relphot.config import DbSettings
from relphot.variables import _PSF_FAINT_ZP_CSV, _frame_stem, _read_psf_fwhm

logger = logging.getLogger(__name__)

__all__ = [
    "DataGap",
    "PsfVerdict",
    "data_gap_reasons",
    "find_gaps",
    "gap_verdict",
    "psf_systematic_reasons",
    "psf_systematic_verdict",
]

#: the search transit events of one night with a window
_EVENTS_SQL = """
    SELECT det_id, obj_id, tc_bjd_tdb, duration_h FROM relphot.detection
    WHERE night_id = %s AND kind = 'transit' AND origin = 'search'
      AND tc_bjd_tdb IS NOT NULL AND duration_h IS NOT NULL
    ORDER BY det_id
"""

_FRAMES_SQL = """
    SELECT frame_index, file_path, bjd_tdb, kept FROM relphot.frame
    WHERE night_id = %s ORDER BY frame_index
"""

_LC_SQL = """
    SELECT obj_id, frame_index, bjd_tdb, flux, flux_err FROM relphot.lightcurve
    WHERE night_id = %s AND obj_id = ANY(%s)
"""


# --------------------------------------------------------------------------------------------
# DATA_GAP
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DataGap:
    """A pause in a night's frames: from the last frame before it to the first one after it."""

    start: float  # bjd_tdb of the last frame before the gap
    end: float  # bjd_tdb of the first frame after the gap
    frame_before: int
    frame_after: int

    @property
    def minutes(self) -> float:
        return (self.end - self.start) * 1440.0


def find_gaps(
    times: Sequence[float] | np.ndarray,
    frame_indices: Sequence[int] | np.ndarray,
    settings: DbSettings | None = None,
) -> list[DataGap]:
    """The gaps of a night, from its kept frames' times (days) and frame indices.

    A gap is a spacing between consecutive frames longer than ``auto_gap_cadences`` times the
    night's median spacing and than ``auto_gap_min_minutes``. Fewer than three frames: none.
    """
    s = settings if settings is not None else DbSettings()
    t = np.asarray(times, dtype=float)
    idx = np.asarray(frame_indices)
    keep = np.isfinite(t)
    t, idx = t[keep], idx[keep]
    if t.size < 3:
        return []
    order = np.argsort(t, kind="stable")
    t, idx = t[order], idx[order]
    spacing = np.diff(t)
    cadence = float(np.median(spacing))
    threshold = max(s.auto_gap_cadences * cadence, s.auto_gap_min_minutes / 1440.0)
    return [
        DataGap(float(t[i]), float(t[i + 1]), int(idx[i]), int(idx[i + 1]))
        for i in np.flatnonzero(spacing > threshold)
    ]


def gap_verdict(
    tc: float,
    duration_h: float,
    frame_times: Sequence[float] | np.ndarray,
    gaps: Sequence[DataGap],
    min_side_epochs: int = 1,
) -> str | None:
    """The ``DATA_GAP`` reason of one event, or ``None`` when no gap hides one side of its dip.

    The event window is ``tc +- duration_h / 2``; ``frame_times`` are the night's kept frames.
    The first gap the window overlaps and that leaves fewer than ``min_side_epochs`` frames of the
    window before it or after it decides.
    """
    if not (math.isfinite(tc) and math.isfinite(duration_h) and duration_h > 0):
        return None
    t = np.asarray(frame_times, dtype=float)
    lo = tc - duration_h / 48.0
    hi = tc + duration_h / 48.0
    for gap in gaps:
        if not (lo < gap.end and hi > gap.start):
            continue
        in_window = (t >= lo) & (t <= hi)
        n_before = int(np.count_nonzero(in_window & (t <= gap.start)))
        n_after = int(np.count_nonzero(in_window & (t >= gap.end)))
        if n_before >= min_side_epochs and n_after >= min_side_epochs:
            continue
        ingress_in = gap.start < lo < gap.end
        egress_in = gap.start < hi < gap.end
        if lo >= gap.start and hi <= gap.end:
            where = "its whole window falls in"
        elif ingress_in:
            where = "its ingress falls in"
        elif egress_in:
            where = "its egress falls in"
        else:
            where = "its window runs into"
        if gap.start < tc < gap.end and where != "its whole window falls in":
            where = where.replace("falls in", "and its centre time fall in")
        return (
            f"dip in data gap: {where} a {gap.minutes:.0f} min gap in the data (between frames "
            f"{gap.frame_before} and {gap.frame_after}), so the dip is not observed on one "
            f"side of it ({n_before} epoch{'s' if n_before != 1 else ''} of the window before "
            f"the gap, {n_after} after; at least {min_side_epochs} needed on each side)"
        )
    return None


def _kept_frames(cur: psycopg.Cursor, night_id: int) -> tuple[list[tuple], np.ndarray, np.ndarray]:
    """``(rows, kept times, kept frame indices)`` of a night; a frame is kept unless
    ``kept`` is false."""
    cur.execute(_FRAMES_SQL, (night_id,))
    rows = cur.fetchall()
    kept = [r for r in rows if r[2] is not None and r[3] is not False]
    times = np.array([r[2] for r in kept], dtype=float)
    idx = np.array([r[0] for r in kept], dtype=int)
    return rows, times, idx


def data_gap_reasons(
    cur: psycopg.Cursor,
    night_id: int,
    skip: Collection[int] = (),
    settings: DbSettings | None = None,
) -> dict[int, str]:
    """The ``DATA_GAP`` rule on one night: ``{det_id: reason}`` of the events it rejects.

    Reads only. A night without a gap, or the rule switched off, gives ``{}``. Events in
    ``skip`` are not judged.
    """
    s = settings if settings is not None else DbSettings()
    if not s.auto_gap_enabled:
        return {}
    _rows, times, idx = _kept_frames(cur, night_id)
    gaps = find_gaps(times, idx, s)
    if not gaps:
        return {}
    skip_ids = {int(i) for i in skip}
    cur.execute(_EVENTS_SQL, (night_id,))
    reasons: dict[int, str] = {}
    for det_id, _obj_id, tc, duration_h in cur.fetchall():
        if det_id in skip_ids:
            continue
        why = gap_verdict(float(tc), float(duration_h), times, gaps, s.auto_gap_min_side_epochs)
        if why is not None:
            reasons[det_id] = why
    return reasons


# --------------------------------------------------------------------------------------------
# PSF_SYSTEMATIC
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PsfVerdict:
    """What :func:`psf_systematic_verdict` found for one event."""

    n: int  # epochs with a flux and a PSF width
    r: float  # Pearson correlation of the light curve with psf_fwhm
    retained: float  # delta chi2 of the dip kept after regressing psf_fwhm (NaN: not evaluated)
    corr_hit: bool
    retained_hit: bool

    @property
    def fired(self) -> bool:
        return self.corr_hit or self.retained_hit


def _chi2(y: np.ndarray, w: np.ndarray, columns: Sequence[np.ndarray]) -> float:
    design = np.column_stack(columns) * w[:, None]
    coef, *_ = np.linalg.lstsq(design, y * w, rcond=None)
    resid = y * w - design @ coef
    return float(resid @ resid)


def psf_systematic_verdict(
    bjd: Sequence[float] | np.ndarray,
    flux: Sequence[float] | np.ndarray,
    flux_err: Sequence[float] | np.ndarray,
    psf_fwhm: Sequence[float] | np.ndarray,
    tc: float,
    duration_h: float,
    settings: DbSettings | None = None,
) -> PsfVerdict | None:
    """The ``PSF_SYSTEMATIC`` test of one event (module docstring); ``None`` when not evaluable.

    The arrays are one object's light curve on the night, one entry per epoch, with the PSF
    width of that epoch's frame (NaN where unknown); the event window is ``tc +- duration_h/2``
    (days / hours).
    """
    s = settings if settings is not None else DbSettings()
    t = np.asarray(bjd, dtype=float)
    y = np.asarray(flux, dtype=float)
    e = np.asarray(flux_err, dtype=float)
    p = np.asarray(psf_fwhm, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(p)
    if np.count_nonzero(ok) < s.auto_psf_min_epochs:
        return None
    t, y, e, p = t[ok], y[ok], e[ok], p[ok]
    if not (np.ptp(p) > 0 and np.ptp(y) > 0):
        return None
    r = float(np.corrcoef(y, p)[0, 1])
    corr_hit = abs(r) >= s.auto_psf_corr_min

    retained = math.nan
    retained_hit = False
    half = duration_h / 48.0
    box = (np.abs(t - tc) <= half).astype(float)
    n_in = int(box.sum())
    if n_in >= 2 and t.size - n_in >= 3:
        good_err = np.isfinite(e) & (e > 0)
        scale = float(np.median(e[good_err])) if good_err.any() else 1.0
        w = 1.0 / np.where(good_err, e, scale)
        one = np.ones_like(y)
        dchi_box = _chi2(y, w, [one]) - _chi2(y, w, [one, box])
        if dchi_box > 0:
            dchi_box_psf = _chi2(y, w, [one, p]) - _chi2(y, w, [one, p, box])
            retained = dchi_box_psf / dchi_box
            retained_hit = retained < s.auto_psf_retained_max
    return PsfVerdict(int(t.size), r, retained, corr_hit, retained_hit)


def _psf_reason(v: PsfVerdict, s: DbSettings) -> str:
    parts = []
    if v.corr_hit:
        parts.append(
            f"r = {v.r:+.2f} with psf_fwhm over {v.n} epochs (|r| >= {s.auto_psf_corr_min:g})"
        )
    if v.retained_hit:
        parts.append(
            f"only {v.retained * 100.0:.0f} % of the dip's delta chi2 survives a regression on "
            f"psf_fwhm (< {s.auto_psf_retained_max * 100.0:.0f} %)"
        )
    return "PSF systematic: the light curve follows the per-frame PSF width: " + " and ".join(parts)


def _frame_psf_widths(rows: Sequence[tuple]) -> dict[int, float]:
    """``frame_index -> psf_fwhm`` of a night's frames, from the ``psf_faint_zp.csv`` next to each
    frame file (read once per directory); frames without a path, file or row are missing."""
    tables: dict[Path, dict[str, float]] = {}
    widths: dict[int, float] = {}
    for frame_index, file_path, _bjd, _kept in rows:
        if not file_path:
            continue
        path = Path(file_path)
        if path.parent not in tables:
            tables[path.parent] = _read_psf_fwhm(path.parent / _PSF_FAINT_ZP_CSV)
        value = tables[path.parent].get(_frame_stem(path))
        if value is not None and math.isfinite(value) and value > 0:
            widths[int(frame_index)] = float(value)
    return widths


def psf_systematic_reasons(
    cur: psycopg.Cursor,
    night_id: int,
    skip: Collection[int] = (),
    settings: DbSettings | None = None,
) -> dict[int, str]:
    """The ``PSF_SYSTEMATIC`` rule on one night: ``{det_id: reason}`` of the events it rejects.

    Reads only. A night with the rule switched off or no ``psf_faint_zp.csv`` next to its frames
    gives ``{}``; events in ``skip`` are not judged.
    """
    s = settings if settings is not None else DbSettings()
    if not s.auto_psf_enabled:
        return {}
    rows, _times, _idx = _kept_frames(cur, night_id)
    widths = _frame_psf_widths(rows)
    if not widths:
        return {}
    skip_ids = {int(i) for i in skip}
    cur.execute(_EVENTS_SQL, (night_id,))
    events = [row for row in cur.fetchall() if row[0] not in skip_ids]
    if not events:
        return {}
    cur.execute(_LC_SQL, (night_id, sorted({int(e[1]) for e in events})))
    lcs = {obj_id: (fi, bjd, flux, err) for obj_id, fi, bjd, flux, err in cur.fetchall()}
    reasons: dict[int, str] = {}
    for det_id, obj_id, tc, duration_h in events:
        lc = lcs.get(obj_id)
        if lc is None or lc[0] is None or lc[1] is None or lc[2] is None:
            continue
        frame_index, bjd, flux, err = lc
        frames = [int(i) for i in frame_index]
        verdict = psf_systematic_verdict(
            bjd, flux, err if err is not None else [math.nan] * len(frames),
            [widths.get(i, math.nan) for i in frames], float(tc), float(duration_h), s,
        )
        if verdict is not None and verdict.fired:
            reasons[det_id] = _psf_reason(verdict, s)
    return reasons
