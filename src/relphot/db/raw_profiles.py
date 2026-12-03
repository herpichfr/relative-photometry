"""Per-archive raw-FITS header profiles for the raw-data inventory (schema v17).

Every archive (T80S, ROBO43, ...) writes its own header keywords and conventions: the T80S
``.fits.fz`` files keep the image header in HDU 1, ROBO43 flags bias/dark/flat frames only in
OBJECT (``IMAGETYP`` is always ``LIGHT``), right ascensions are hours-sexagesimal in one archive
and decimal degrees in another. A :class:`RawProfile` lists, per core field, the ordered header
keywords to try and the ordered rules that classify the frame type; :func:`normalise` turns one
header into the core columns of ``relphot.raw_frame``. A new archive is one more
:class:`RawProfile` plus one more :class:`ArchiveConfig` in :func:`default_archives`; nothing
else changes.

The full header is stored as well (``relphot.raw_header``), so a corrected profile can re-derive the
core columns without reading the raw files again (``relphot db scan-raw --renormalise``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

__all__ = [
    "CALIBRATION_TYPES",
    "DEFAULT_ROOT",
    "FRAME_TYPES",
    "PROFILES",
    "ArchiveConfig",
    "RawProfile",
    "TypeRule",
    "classify_frame_type",
    "default_archives",
    "is_fits_name",
    "normalise",
    "parse_angle",
    "parse_datetime",
    "parse_float",
    "read_header",
    "stem_of",
]

FRAME_TYPES = ("science", "bias", "dark", "flat", "focus", "other", "unknown")
CALIBRATION_TYPES = ("bias", "dark", "flat", "focus")
DEFAULT_ROOT = Path("/mnt/sto01")

# longest first: the first matching suffix is stripped to give the stem
_FITS_SUFFIXES = (".fits.fz", ".fit.fz", ".fits", ".fit", ".fz")
_MJD_EPOCH = datetime(1858, 11, 17, tzinfo=UTC)


def is_fits_name(name: str) -> bool:
    """Whether a file name is a FITS file the inventory records (``.fits``, ``.fit``, ``.fz``)."""
    return name.lower().endswith(_FITS_SUFFIXES)


def stem_of(name: str) -> str:
    """File name without its FITS suffix: ``TOO-1.fits.fz`` -> ``TOO-1``."""
    lowered = name.lower()
    for suffix in _FITS_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return name


# --------------------------------------------------------------------------
# value parsers
# --------------------------------------------------------------------------


def parse_float(value: Any) -> float | None:
    """A finite float from a header value (numbers, or strings with ``.`` or ``,`` decimals)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip().replace(",", "."))
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _parse_sexagesimal(text: str) -> float | None:
    parts = [p for p in re.split(r"[:\s]+", text.strip()) if p]
    if not 1 <= len(parts) <= 3:
        return None
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        return None
    sign = -1.0 if parts[0].startswith("-") else 1.0
    total = abs(numbers[0])
    for divisor, number in zip((60.0, 3600.0), numbers[1:], strict=False):
        total += abs(number) / divisor
    return sign * total


def parse_angle(value: Any, *, is_ra: bool) -> float | None:
    """An angle in degrees. A number (or numeric string) is already degrees; ``hh:mm:ss`` /
    ``hh mm ss`` is hours for a right ascension (x 15) and degrees for a declination."""
    number = parse_float(value)
    if number is not None:
        return number
    if not isinstance(value, str):
        return None
    sexagesimal = _parse_sexagesimal(value)
    if sexagesimal is None:
        return None
    return sexagesimal * 15.0 if is_ra else sexagesimal


def parse_datetime(value: Any) -> datetime | None:
    """A timezone-aware UTC datetime from an ISO ``DATE-OBS`` string."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace(" ", "T")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _mjd(moment: datetime) -> float:
    return (moment - _MJD_EPOCH).total_seconds() / 86400.0


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _integer(value: Any) -> int | None:
    number = parse_float(value)
    return None if number is None else int(number)


# --------------------------------------------------------------------------
# profiles
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TypeRule:
    """One frame-type rule: ``pattern`` (case-insensitive ``re.search``) on the header value of
    ``source`` (``"imagetyp"``, ``"object"``) or on the file name (``"file_name"``)."""

    source: str
    pattern: str
    frame_type: str


_DEFAULT_KEYS: dict[str, tuple[str, ...]] = {
    "instrument": ("INSTRUME",),
    "imagetyp": ("IMAGETYP", "OBSTYPE", "FRAMETYP"),
    "object": ("OBJECT",),
    "filter": ("FILTER",),
    "exptime": ("EXPTIME", "EXPOSURE"),
    "date_obs": ("DATE-OBS", "DATE"),
    "ra": ("RA", "OBJCTRA"),
    "dec": ("DEC", "OBJCTDEC"),
    "airmass": ("AIRMASS",),
    "ccd_temp": ("CCD-TEMP",),
    "naxis1": ("NAXIS1",),
    "naxis2": ("NAXIS2",),
}

# last resort, for any profile, when no profile rule matched
_FALLBACK_FILE_RULES = (
    TypeRule("file_name", r"(^|[-_ ])(bias|zero)([-_ .0-9]|$)", "bias"),
    TypeRule("file_name", r"(^|[-_ ])dark([-_ .0-9]|$)", "dark"),
    TypeRule("file_name", r"flat", "flat"),
    TypeRule("file_name", r"focus", "focus"),
)


@dataclass(frozen=True)
class RawProfile:
    """Header keywords and frame-type rules of one instrument."""

    name: str
    instrument: str | None = None  # used when the header has no INSTRUME
    keys: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: dict(_DEFAULT_KEYS))
    type_rules: tuple[TypeRule, ...] = ()

    def lookup(self, header: Mapping[str, Any], name: str) -> Any:
        """The first non-empty header value among this profile's keywords for ``name``."""
        for key in self.keys.get(name, ()):
            value = header.get(key)
            if value is not None and value != "":
                return value
        return None


T80S_PROFILE = RawProfile(
    name="t80cam",
    instrument="T80Cam",
    type_rules=(
        TypeRule("imagetyp", r"^(zero|bias)$", "bias"),
        TypeRule("imagetyp", r"flat", "flat"),
        TypeRule("imagetyp", r"dark", "dark"),
        TypeRule("imagetyp", r"^(object|science|light)$", "science"),
    ),
)

# ROBO43 writes IMAGETYP = LIGHT for every frame; only OBJECT says bias / dark / flat
ROBO43_PROFILE = RawProfile(
    name="qhy600m",
    instrument="QHY600M",
    type_rules=(
        TypeRule("object", r"^bias", "bias"),
        TypeRule("object", r"^dark", "dark"),
        TypeRule("object", r"flat", "flat"),
        TypeRule("object", r"^snapshot", "other"),
        TypeRule("imagetyp", r"^(light|object|science)$", "science"),
    ),
)

PROFILES: dict[str, RawProfile] = {p.name: p for p in (T80S_PROFILE, ROBO43_PROFILE)}


@dataclass(frozen=True)
class ArchiveConfig:
    """One archive: raw files in ``raw_root/<night>``, pipeline output in ``reduced_root``."""

    archive: str
    telescope: str | None
    profile: RawProfile
    raw_root: Path
    reduced_root: Path | None = None


def default_archives(root: Path = DEFAULT_ROOT) -> dict[str, ArchiveConfig]:
    """The archives under ``root`` (``/mnt/sto01``): ``<root>/<ARCHIVE>/{raw,reduced}``."""
    return {
        name: ArchiveConfig(
            archive=name,
            telescope=name,
            profile=profile,
            raw_root=root / name / "raw",
            reduced_root=root / name / "reduced",
        )
        for name, profile in (("T80S", T80S_PROFILE), ("ROBO43", ROBO43_PROFILE))
    }


# --------------------------------------------------------------------------
# header reading and normalisation
# --------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """A header card value as a JSON-storable scalar (no NaN, no NUL, no astropy Undefined)."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value.replace("\x00", "")
    return None if type(value).__name__ == "Undefined" else str(value).replace("\x00", "")


def read_header(path: Path) -> dict[str, Any]:
    """All cards of a FITS file's primary header and of its first extension, as one dict.

    The extension (the image of a ``.fits.fz`` file) overrides the primary header; COMMENT/HISTORY
    and blank cards are dropped. Raises whatever astropy raises for an unreadable file.
    """
    from astropy.io import fits

    merged: dict[str, Any] = {}
    with fits.open(path, memmap=False) as hdul:
        headers = [hdul[0].header]
        if len(hdul) > 1:
            headers.append(hdul[1].header)
        for header in headers:
            for card in header.cards:
                key = card.keyword
                if key and key not in ("COMMENT", "HISTORY"):
                    merged[key] = _json_safe(card.value)
    return merged


def classify_frame_type(header: Mapping[str, Any], file_name: str, profile: RawProfile) -> str:
    """The frame type from the profile's rules, then generic file-name rules, else ``unknown``."""
    sources = {
        "imagetyp": _text(profile.lookup(header, "imagetyp")),
        "object": _text(profile.lookup(header, "object")),
        "file_name": file_name,
    }
    for rule in (*profile.type_rules, *_FALLBACK_FILE_RULES):
        value = sources.get(rule.source)
        if value and re.search(rule.pattern, value, flags=re.IGNORECASE):
            return rule.frame_type
    return "unknown"


def normalise(header: Mapping[str, Any], file_name: str, profile: RawProfile) -> dict[str, Any]:
    """The core ``raw_frame`` columns of one header.

    ``mjd`` is always derived from ``DATE-OBS`` (the ``MJD-OBS`` card of some archives holds a JD).
    """
    moment = parse_datetime(profile.lookup(header, "date_obs"))
    return {
        "instrument": _text(profile.lookup(header, "instrument")) or profile.instrument,
        "frame_type": classify_frame_type(header, file_name, profile),
        "object": _text(profile.lookup(header, "object")),
        "filter": _text(profile.lookup(header, "filter")),
        "exptime": parse_float(profile.lookup(header, "exptime")),
        "date_obs": moment,
        "mjd": None if moment is None else _mjd(moment),
        "ra_deg": parse_angle(profile.lookup(header, "ra"), is_ra=True),
        "dec_deg": parse_angle(profile.lookup(header, "dec"), is_ra=False),
        "airmass": parse_float(profile.lookup(header, "airmass")),
        "ccd_temp": parse_float(profile.lookup(header, "ccd_temp")),
        "naxis1": _integer(profile.lookup(header, "naxis1")),
        "naxis2": _integer(profile.lookup(header, "naxis2")),
    }
