"""Pipeline evidence and the derived status of a raw frame (raw-data inventory, schema v17).

:func:`read_night_evidence` reads what the robo43 reduction pipeline and relphot left in a night's
reduced directory (``proc_status.csv``, ``astrometry_status.csv``, ``integrity_check.txt``,
``change_log.jsonl``, ``inputs_all.txt``, ``psf/``, ``relphot/night.report.csv``, the night's
``*.pipeline.log`` and an ``UNUSABLE.txt`` marker) and returns, per raw-file stem, the evidence
columns of ``relphot.raw_frame``. Paths inside those files are staging paths (``/ssdsto1/...``);
they are never used: frames are keyed by night directory and file stem, and product paths are
rebuilt from the permanent reduced directory.

:func:`derive_status` turns one frame's evidence, the manual/marker :class:`Rule` rows and the
night's context into the single ``status`` / ``status_reason`` / ``status_note`` of the web tab.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from relphot.db.raw_profiles import CALIBRATION_TYPES, stem_of

__all__ = [
    "EVIDENCE_COLUMNS",
    "NightEvidence",
    "Rule",
    "StatusResult",
    "derive_status",
    "read_night_evidence",
    "rule_matches",
    "status_signature",
]

EVIDENCE_COLUMNS = (
    "proc_state",
    "fail_stage",
    "fail_step",
    "fail_message",
    "steps_applied",
    "steps_skipped",
    "astrom_state",
    "astrom_rms_arcsec",
    "fwhm_arcsec",
    "phot_state",
    "integrity_state",
    "relphot_reason",
    "product_path",
    "forced_catalog_path",
    "evidence_source",
)

_DEFAULT_STEPS = ("overscan", "trim", "bias", "dark", "flat", "mask", "cosmics", "gain", "weight")
_FRAME_STAGES = ("integrity", "reduce", "astrometry", "photometry", "forced", "psf")
_PRODUCT_SUFFIX = "_proc.fits"
_FORCED_SUFFIX = "_proc_forced_catalog.csv"
_MAX_MESSAGE = 500


# --------------------------------------------------------------------------
# rules
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """A manual or marker disposition: which frames it covers and why they are left out."""

    rule_id: int | None
    archive: str
    reason: str
    note: str
    night_label: str | None = None
    object: str | None = None
    frame_type: str | None = None
    date_obs_from: datetime | None = None
    date_obs_to: datetime | None = None
    source: str = "manual"
    active: bool = True


def rule_matches(
    rule: Rule,
    *,
    archive: str,
    night_label: str,
    object_name: str | None,
    frame_type: str,
    date_obs: datetime | None,
) -> bool:
    """Whether ``rule`` covers a frame.

    A rule without ``frame_type`` covers science frames only (a night's bias and flat frames still
    serve the calibrations). ``date_obs_from`` is inclusive, ``date_obs_to`` exclusive; a frame
    without ``date_obs`` is outside any rule that has a time bound.
    """
    if not rule.active or rule.archive != archive:
        return False
    if rule.night_label is not None and rule.night_label != night_label:
        return False
    if rule.object is not None and (object_name or "").casefold() != rule.object.casefold():
        return False
    if frame_type != (rule.frame_type or "science"):
        return False
    if rule.date_obs_from is not None and (date_obs is None or date_obs < rule.date_obs_from):
        return False
    return not (rule.date_obs_to is not None and (date_obs is None or date_obs >= rule.date_obs_to))


# --------------------------------------------------------------------------
# evidence
# --------------------------------------------------------------------------


@dataclass
class NightEvidence:
    """What a night's reduced directory says: evidence per raw stem, calibration inputs, marker."""

    frames: dict[str, dict[str, Any]] = field(default_factory=dict)
    calib_inputs: list[tuple[str, str]] = field(default_factory=list)  # (night_label, stem)
    marker_note: str | None = None
    signature: float | None = None


def _status_paths(reduced_dir: Path, night_label: str) -> list[Path]:
    return [
        reduced_dir / "proc_status.csv",
        reduced_dir / "astrometry_status.csv",
        reduced_dir / "integrity_check.txt",
        reduced_dir / "change_log.jsonl",
        reduced_dir / "inputs_all.txt",
        reduced_dir / "UNUSABLE.txt",
        reduced_dir / f"{night_label}.pipeline.log",
        reduced_dir / "relphot" / "night.report.csv",
        reduced_dir / "psf",
        reduced_dir,
    ]


def status_signature(reduced_dir: Path | None, night_label: str) -> float | None:
    """Newest mtime of the status files (and of the reduced and ``psf`` directories), or None
    when the night has no reduced directory. Unchanged between scans = nothing to re-read."""
    if reduced_dir is None or not reduced_dir.is_dir():
        return None
    mtimes = []
    for path in _status_paths(reduced_dir, night_label):
        try:
            mtimes.append(path.stat().st_mtime)
        except OSError:
            continue
    return max(mtimes) if mtimes else None


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", errors="replace") as handle:
        return list(csv.DictReader(handle))


def _as_float(value: str | None) -> float | None:
    try:
        number = float(value) if value not in (None, "") else None
    except ValueError:
        return None
    return number if number is not None and math.isfinite(number) else None


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in ("true", "1", "1.0", "yes")


def _list_names(directory: Path) -> set[str]:
    try:
        return {entry.name for entry in os.scandir(directory)}
    except OSError:
        return set()


def _raw_stem(name: str) -> str:
    """Stem of a raw or product file name (``_proc.fits`` product suffix removed)."""
    if name.endswith(_PRODUCT_SUFFIX):
        return name[: -len(_PRODUCT_SUFFIX)]
    return stem_of(name)


def _blank() -> dict[str, Any]:
    return dict.fromkeys(EVIDENCE_COLUMNS)


def _proc_state(row: Mapping[str, str]) -> str:
    status = (row.get("proc_status") or "").strip()
    code = (row.get("proc_code") or "").strip()
    if status == "reduction_error" or code == "4":
        return "reduce_failed"
    if status == "reduced" or code == "0":
        return "reduced"
    return "reduced_degraded"


def _fail_step(error: str, applied: list[str], skipped: list[str], expected: Sequence[str]) -> str:
    if "failed to read raw frame" in error:
        return "read"
    done = {*applied, *skipped}
    for step in expected:
        if step not in done:
            return step
    return "unknown"


def _last_pipeline_marker(path: Path) -> str | None:
    """The last PIPELINE_FAIL / PIPELINE_DONE line of a night's pipeline log, if it is a FAIL."""
    if not path.is_file():
        return None
    last = None
    for line in path.read_text(errors="replace").splitlines():
        if "PIPELINE_FAIL" in line or "PIPELINE_DONE" in line:
            last = line.strip()
    return last if last and "PIPELINE_FAIL" in last else None


def read_night_evidence(reduced_dir: Path | None, night_label: str) -> NightEvidence:
    """The pipeline evidence of one night, per raw-file stem (see the module docstring)."""
    evidence = NightEvidence()
    if reduced_dir is None or not reduced_dir.is_dir():
        return evidence
    evidence.signature = status_signature(reduced_dir, night_label)
    names = _list_names(reduced_dir)
    psf_names = _list_names(reduced_dir / "psf")
    frames = evidence.frames

    def entry(stem: str) -> dict[str, Any]:
        return frames.setdefault(stem, _blank())

    marker = reduced_dir / "UNUSABLE.txt"
    if marker.is_file():
        lines = [ln.strip() for ln in marker.read_text(errors="replace").splitlines() if ln.strip()]
        evidence.marker_note = (lines[0] if lines else "UNUSABLE.txt")[:_MAX_MESSAGE]

    # expected reduction step order of this night (the pipeline writes it per frame)
    expected: tuple[str, ...] = _DEFAULT_STEPS
    log_path = reduced_dir / "change_log.jsonl"
    if log_path.is_file():
        longest: list[str] = []
        with log_path.open(errors="replace") as handle:
            for line in handle:
                try:
                    steps = [s["step"] for s in json.loads(line).get("steps", [])]
                except (ValueError, KeyError, TypeError):
                    continue
                if len(steps) > len(longest):
                    longest = steps
        if longest:
            expected = tuple(longest)

    astrom_rows = _read_csv(reduced_dir / "astrometry_status.csv")
    astrom_by_stem = {_raw_stem(r.get("raw_name", "")): r for r in astrom_rows}

    # --- reduction: proc_status.csv, else the products that exist ---
    for row in _read_csv(reduced_dir / "proc_status.csv"):
        stem = _raw_stem(row.get("raw_name", ""))
        if not stem:
            continue
        item = entry(stem)
        item["evidence_source"] = "proc_status.csv"
        item["proc_state"] = _proc_state(row)
        item["steps_applied"] = [s for s in (row.get("steps_applied") or "").split(";") if s]
        item["steps_skipped"] = [s for s in (row.get("steps_skipped") or "").split(";") if s]
        item["fwhm_arcsec"] = _as_float(row.get("fwhm_arcsec"))
        error = (row.get("error") or "").strip()
        if item["proc_state"] == "reduce_failed":
            item["fail_stage"] = "reduce"
            item["fail_message"] = error[:_MAX_MESSAGE] or None
            item["fail_step"] = _fail_step(
                error, item["steps_applied"], item["steps_skipped"], expected
            )
        product = Path(row.get("product_path") or "").name
        if product and product in names:
            item["product_path"] = str(reduced_dir / product)
    for name in names:
        if name.endswith(_PRODUCT_SUFFIX):
            item = entry(name[: -len(_PRODUCT_SUFFIX)])
            if item["proc_state"] is None:
                item["evidence_source"] = "product_file"
                item["proc_state"] = "reduced"
            if item["product_path"] is None:
                item["product_path"] = str(reduced_dir / name)

    # --- astrometry ---
    if astrom_rows:
        for item in frames.values():
            if item["proc_state"] in ("reduced", "reduced_degraded"):
                item["astrom_state"] = "not_run"
        for stem, row in astrom_by_stem.items():
            item = entry(stem)
            item["astrom_rms_arcsec"] = _as_float(row.get("rms_arcsec"))
            error = (row.get("error") or "").strip()
            if _truthy(row.get("solved")):
                item["astrom_state"] = "solved"
            else:
                item["astrom_state"] = "rejected_rms" if "exceeds rms_max" in error else "failed"
                item["fail_stage"] = item["fail_stage"] or "astrometry"
                item["fail_message"] = item["fail_message"] or error[:_MAX_MESSAGE] or None

    # --- photometry: the forced PSF catalogue of each frame ---
    has_catalogues = any(n.endswith(_FORCED_SUFFIX) for n in psf_names)
    for stem, item in frames.items():
        catalogue = f"{stem}{_FORCED_SUFFIX}"
        if catalogue in psf_names:
            item["phot_state"] = "psf_ok"
            item["forced_catalog_path"] = str(reduced_dir / "psf" / catalogue)
        elif has_catalogues and item["astrom_state"] == "solved":
            item["phot_state"] = "failed"
        elif item["proc_state"] in ("reduced", "reduced_degraded"):
            item["phot_state"] = "not_run"

    # --- integrity check ---
    integrity = reduced_dir / "integrity_check.txt"
    if integrity.is_file():
        for line in integrity.read_text(errors="replace").splitlines():
            match = re.match(r"^(\S+)\s+(OK|BAD)\b", line)
            if match:
                entry(stem_of(match.group(1)))["integrity_state"] = match.group(2).lower()

    # --- relphot's own per-frame verdict ---
    report = _read_csv(reduced_dir / "relphot" / "night.report.csv")
    for row in report:
        if "kept" not in row or _as_float(row.get("kept")) != 0.0:
            continue
        if (_as_float(row.get("quality_dropped")) or 0.0) > 0:
            reason = "quality_dropped"
        elif (_as_float(row.get("flagged")) or 0.0) > 0:
            reason = "flagged"
        else:
            reason = (row.get("reason") or "").strip() or "dropped"
        entry(_raw_stem(row.get("file", "")))["relphot_reason"] = reason

    # --- a night-level pipeline failure explains frames that never got a catalogue ---
    failure = _last_pipeline_marker(reduced_dir / f"{night_label}.pipeline.log")
    if failure:
        match = re.search(r"PIPELINE_FAIL:?\s*(\w+)", failure)
        stage = match.group(1) if match else "other"
        if stage in _FRAME_STAGES:
            for item in frames.values():
                if (
                    item["proc_state"] in ("reduced", "reduced_degraded")
                    and item["phot_state"] != "psf_ok"
                    and item["fail_stage"] is None
                ):
                    item["fail_stage"] = stage
                    item["fail_message"] = failure[:_MAX_MESSAGE]

    # --- calibration frames the night's reduction read (they may come from other nights) ---
    inputs = reduced_dir / "inputs_all.txt"
    if inputs.is_file():
        for line in inputs.read_text(errors="replace").splitlines():
            path = Path(line.strip())
            if path.name:
                evidence.calib_inputs.append((path.parent.name, stem_of(path.name)))
    return evidence


# --------------------------------------------------------------------------
# derived status
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class StatusResult:
    status: str
    reason: str | None = None
    note: str | None = None
    rule_id: int | None = None


def derive_status(
    row: Mapping[str, Any],
    rules: Sequence[Rule],
    *,
    night_has_science: bool,
    night_has_reduced_dir: bool,
) -> StatusResult:
    """The single status of a raw frame; the first matching case wins.

    1 used / 2 dropped_relphot (loaded into relphot, kept or not) / 3 dropped_astrometry /
    4 failed_reduction / 5 unreadable (header or integrity, for a frame the pipeline never saw) /
    6 excluded (a rule) /
    7 calibration / 8 failed_other (a later pipeline stage failed) / 9 reduced (pipeline done or
    partly done, not in relphot) / 10 not_processed. Pipeline evidence (1-4) beats a rule that also
    matches; the rule is then only mentioned in the note.
    """
    matched = next(
        (
            r
            for r in rules
            if rule_matches(
                r,
                archive=row["archive"],
                night_label=row["night_label"],
                object_name=row.get("object"),
                frame_type=row["frame_type"],
                date_obs=row.get("date_obs"),
            )
        ),
        None,
    )
    ignored = f"rule {matched.reason} ignored: frame has pipeline evidence" if matched else None
    proc = row.get("proc_state")
    reduced = proc in ("reduced", "reduced_degraded")

    if row.get("relphot_state") == "kept":
        return StatusResult("used", None, ignored)
    if row.get("relphot_state") == "dropped":
        return StatusResult("dropped_relphot", row.get("relphot_reason") or "dropped", ignored)
    if row.get("astrom_state") in ("rejected_rms", "failed"):
        reason = "astrometry_rms" if row["astrom_state"] == "rejected_rms" else "astrometry_failed"
        return StatusResult("dropped_astrometry", reason, row.get("fail_message") or ignored)
    if proc == "reduce_failed":
        reason = row.get("fail_step") or "reduce"
        return StatusResult("failed_reduction", reason, row.get("fail_message") or ignored)
    if proc is None and not row.get("header_ok", True):
        return StatusResult("unreadable", "header_unreadable", row.get("header_error"))
    if proc is None and row.get("integrity_state") == "bad":
        return StatusResult("unreadable", "integrity_bad")
    if matched is not None:
        note = matched.note + (" [reduced before exclusion]" if reduced else "")
        return StatusResult("excluded", matched.reason, note, matched.rule_id)
    if row["frame_type"] in CALIBRATION_TYPES:
        reason = None if night_has_science else "calibration_only_night"
        return StatusResult("calibration", reason)
    if row.get("fail_stage") and reduced:
        return StatusResult("failed_other", f"{row['fail_stage']}_failed", row.get("fail_message"))
    if row.get("phot_state") == "failed":
        return StatusResult("failed_other", "psf_missing")
    if reduced:
        done = row.get("phot_state") == "psf_ok"
        return StatusResult("reduced", "not_loaded_in_relphot" if done else "pipeline_incomplete")
    if row["frame_type"] != "science":
        return StatusResult("not_processed", "not_science")
    reason = "not_in_pipeline_inputs" if night_has_reduced_dir else "not_yet_processed"
    return StatusResult("not_processed", reason)
