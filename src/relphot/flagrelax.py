"""Advisory relaxation of PSF FLAGS bits on unguided nights.

An unguided mount drifts hundreds of pixels during a night. With the night's hot-pixel mask
(0.6 % of the pixels, 5-79 sigma on ROBO43 20250909) every star then sits within one PSF FWHM of
a masked pixel in a third to two thirds of the frames, so PSF FLAGS bit 16
(``scripts/psf/psfphot.py`` ``FLAG_DOC``: the masked pixels are excluded from the fit and the flux
stays valid) would disqualify every star as a reference or comparison star and every such epoch
from the light curves.

:func:`resolve_flag_relaxation` decides, once per night, from the telescope and the frame drift
that :mod:`relphot.border` measures, which FLAGS bits are accepted as *advisory*
(``FlagRelaxSettings`` in :mod:`relphot.config`); the bits go into
``settings.flag_relax.active_bits``, which :func:`flags_clean` (reference, comparison, tails) and
:func:`relphot.lightcurve.compute_light_curves` read. With ``active_bits == 0`` (every T80S night,
every guided ROBO43 night) :func:`flags_clean` is exactly ``flags == 0`` and the light-curve mask is
exactly ``lightcurve.bad_flag_mask``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from relphot.border import detector_info, measure_frame_offsets

if TYPE_CHECKING:
    from relphot.config import Settings
    from relphot.match import MatchedNight

logger = logging.getLogger(__name__)

__all__ = [
    "FlagRelaxInfo",
    "advisory_bits_text",
    "drift_span_px",
    "flags_clean",
    "resolve_flag_relaxation",
]

#: Wording of the FLAGS bits that can be relaxed, for the log, the database and the web.
_BIT_TEXT = {16: "hot-pixel proximity"}


def flags_clean(flags: np.ndarray, relax_bits: int = 0) -> np.ndarray:
    """Boolean mask of the epochs whose FLAGS are 0 once the ``relax_bits`` are ignored.

    ``relax_bits == 0`` is exactly ``flags == 0``. An absent epoch (FLAGS ``-1``) is never clean.
    """
    if not relax_bits:
        return flags == 0
    return (flags & ~int(relax_bits)) == 0


def drift_span_px(night: MatchedNight, min_common: int = 20) -> float:
    """The night's measured frame drift in pixels: the larger of the dx and dy ranges.

    Uses :func:`relphot.border.measure_frame_offsets` (the drift ``border.py`` logs). NaN when no
    frame has an offset.
    """
    dx, dy = measure_frame_offsets(night, min_common=min_common)
    spans = [float(np.nanmax(a) - np.nanmin(a)) for a in (dx, dy) if np.isfinite(a).any()]
    return max(spans) if spans else float("nan")


def advisory_bits_text(bits: int) -> str:
    """``"hot-pixel proximity (PSF bit 16)"`` for the set bits of ``bits`` (``""`` for 0)."""
    parts = []
    for b in range(16):
        value = 1 << b
        if int(bits) & value:
            name = _BIT_TEXT.get(value)
            parts.append(f"{name} (PSF bit {value})" if name else f"PSF bit {value}")
    return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class FlagRelaxInfo:
    """What :func:`resolve_flag_relaxation` decided for one night."""

    telescope: str
    drift_px: float
    threshold_px: float
    bits: int
    applied: bool

    def summary(self) -> str:
        """One line for the log and the command output."""
        if not self.applied:
            return "flag relaxation: not applied"
        return (
            f"flag relaxation APPLIED: unguided {self.telescope} "
            f"(frame drift {self.drift_px:.0f} px >= {self.threshold_px:.0f} px); "
            f"{advisory_bits_text(self.bits)} accepted, advisory"
        )


def resolve_flag_relaxation(
    night: MatchedNight, settings: Settings
) -> tuple[Settings, FlagRelaxInfo]:
    """``settings`` with ``flag_relax.active_bits`` / ``measured_drift_px`` set for ``night``.

    The relaxation applies when ``flag_relax.enabled``, ``relax_bits`` is not 0, the telescope of
    the master frame is one of ``flag_relax.telescopes`` (case-insensitive) and the measured drift
    (:func:`drift_span_px`) is at least ``flag_relax.unguided_drift_px``. Otherwise
    ``active_bits`` is 0 and the strict FLAGS rules stay. Whatever the settings held for the two
    resolved fields is overwritten. Logs a WARNING when the relaxation is applied.
    """
    cfg = settings.flag_relax
    strict = replace(cfg, active_bits=0, measured_drift_px=0.0)
    telescopes = {t.strip().upper() for t in cfg.telescopes}
    nothing = FlagRelaxInfo("", float("nan"), cfg.unguided_drift_px, 0, False)

    def _done(new_cfg, info: FlagRelaxInfo) -> tuple[Settings, FlagRelaxInfo]:
        if new_cfg == cfg:
            return settings, info
        return replace(settings, flag_relax=new_cfg), info

    if not cfg.enabled or not cfg.relax_bits or not telescopes:
        return _done(strict, nothing)

    master = night.frame_meta[night.master_frame_index]
    telescope = str(getattr(master, "telescope", "") or "").strip()
    if not telescope:
        detector = detector_info(night)
        telescope = detector[2] if detector else ""
    if telescope.upper() not in telescopes:
        return _done(strict, replace(nothing, telescope=telescope))

    drift = drift_span_px(night, settings.border.drift_min_common_stars)
    applied = bool(np.isfinite(drift) and drift >= cfg.unguided_drift_px)
    bits = int(cfg.relax_bits) if applied else 0
    info = FlagRelaxInfo(telescope, drift, float(cfg.unguided_drift_px), bits, applied)
    resolved = replace(
        cfg, active_bits=bits, measured_drift_px=float(drift) if np.isfinite(drift) else 0.0
    )
    if applied:
        logger.warning("%s", info.summary())
    else:
        logger.info(
            "flag relaxation: %s drift %.0f px < %.0f px (guided): FLAGS stay strict",
            telescope, drift, cfg.unguided_drift_px,
        )
    return _done(resolved, info)
