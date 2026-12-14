"""Tests for relphot.db.raw_profiles: header parsing and per-archive normalisation (no database)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from relphot.db.raw_profiles import (
    PROFILES,
    ROBO43_PROFILE,
    T80S_PROFILE,
    default_archives,
    is_fits_name,
    normalise,
    parse_angle,
    parse_datetime,
    parse_float,
    read_header,
    stem_of,
)


def test_fits_names_and_stems() -> None:
    assert is_fits_name("TOO-20251205-013509.fits.fz")
    assert is_fits_name("a.FITS") and is_fits_name("a.fit") and is_fits_name("FOCUS-1.fz")
    assert not is_fits_name("x.png") and not is_fits_name("x.xyls") and not is_fits_name("x.txt")
    assert stem_of("TOO-20251205-013509.fits.fz") == "TOO-20251205-013509"
    assert stem_of("2025-09-10-00-08-55_ROBO43-WASP-4b-V-Bessell_0000.fits") == (
        "2025-09-10-00-08-55_ROBO43-WASP-4b-V-Bessell_0000"
    )
    assert stem_of("FOCUS-20260726-061220.fz") == "FOCUS-20260726-061220"


def test_parse_float_accepts_comma_decimals_and_rejects_non_finite() -> None:
    assert parse_float("1,00000") == 1.0
    assert parse_float(" 90.5 ") == 90.5
    assert parse_float(30) == 30.0
    for bad in (None, True, "abc", float("nan"), float("inf"), "", [1]):
        assert parse_float(bad) is None


def test_parse_angle_hours_for_ra_degrees_for_dec() -> None:
    assert parse_angle("05:18:08.455", is_ra=True) == pytest.approx(79.535229, abs=1e-6)
    assert parse_angle("23 34 14", is_ra=True) == pytest.approx(353.558333, abs=1e-6)
    assert parse_angle(353.557930967347, is_ra=True) == pytest.approx(353.557930967347)
    assert parse_angle("-70:58:01.952", is_ra=False) == pytest.approx(-70.967209, abs=1e-6)
    assert parse_angle("-00 30 00", is_ra=False) == pytest.approx(-0.5)
    assert parse_angle(None, is_ra=True) is None
    assert parse_angle("not an angle", is_ra=False) is None


def test_parse_datetime_is_utc_and_mjd_is_derived_from_it() -> None:
    moment = parse_datetime("2000-01-01T12:00:00.000")
    assert moment == datetime(2000, 1, 1, 12, tzinfo=UTC)
    assert parse_datetime("garbage") is None and parse_datetime(None) is None
    core = normalise({"DATE-OBS": "2000-01-01T12:00:00"}, "x.fits", T80S_PROFILE)
    assert core["mjd"] == pytest.approx(51544.5)


def test_t80s_header_is_normalised() -> None:
    header = {
        "IMAGETYP": "OBJECT", "OBJECT": "MC0087", "FILTER": "R", "EXPTIME": 90.0,
        "DATE-OBS": "2025-12-05T01:33:15.538000", "RA": "05:18:08.455", "DEC": "-70:58:01.952",
        "AIRMASS": 1.55, "INSTRUME": "T80Cam", "CCD-TEMP": -117.5, "NAXIS1": 9648, "NAXIS2": 9340,
    }
    core = normalise(header, "TOO-20251205-013509.fits.fz", T80S_PROFILE)
    assert core["frame_type"] == "science" and core["object"] == "MC0087"
    assert core["filter"] == "R" and core["exptime"] == 90.0 and core["instrument"] == "T80Cam"
    assert core["ra_deg"] == pytest.approx(79.5352, abs=1e-4)
    assert core["dec_deg"] == pytest.approx(-70.9672, abs=1e-4)
    assert (core["naxis1"], core["naxis2"]) == (9648, 9340)
    assert normalise({"IMAGETYP": "ZERO"}, "bias-1.fits.fz", T80S_PROFILE)["frame_type"] == "bias"
    assert normalise({"IMAGETYP": "sky-flat"}, "skyflat-1.fits.fz", T80S_PROFILE)["frame_type"] == (
        "flat"
    )


def test_robo43_frame_type_comes_from_object_not_from_imagetyp() -> None:
    def kind(obj: str) -> str:
        header = {"IMAGETYP": "LIGHT", "OBJECT": obj}
        return normalise(header, f"x_ROBO43-{obj}_0000.fits", ROBO43_PROFILE)["frame_type"]

    assert kind("WASP-4b") == "science" and kind("OrionNebula") == "science"
    assert kind("bias") == "bias" and kind("Bias") == "bias"
    assert kind("SkyFlat") == "flat" and kind("FlatV") == "flat" and kind("FlatClear") == "flat"
    assert kind("Dark") == "dark" and kind("Snapshot") == "other"


def test_ra_dec_of_robo43_are_degrees_and_mjd_card_is_ignored() -> None:
    header = {
        "IMAGETYP": "LIGHT", "OBJECT": "WASP-4b", "RA": 353.557930967347, "DEC": -42.0606751596078,
        "DATE-OBS": "2025-09-10T00:08:55.443", "MJD-OBS": 2461085.8111,  # a JD, not an MJD
        "EXPOSURE": "1,00000",
    }
    core = normalise(header, "a.fits", ROBO43_PROFILE)
    assert core["ra_deg"] == pytest.approx(353.55793)
    assert core["dec_deg"] == pytest.approx(-42.06068)
    assert 60000 < core["mjd"] < 62000
    assert core["exptime"] == 1.0


def test_unknown_type_falls_back_to_the_file_name() -> None:
    assert normalise({}, "bias-20250601-120025.fits.fz", T80S_PROFILE)["frame_type"] == "bias"
    assert normalise({}, "mystery.fits", T80S_PROFILE)["frame_type"] == "unknown"


def test_default_archives_use_the_given_root() -> None:
    archives = default_archives(Path("/data"))
    assert set(archives) == {"T80S", "ROBO43"}
    assert archives["T80S"].raw_root == Path("/data/T80S/raw")
    assert archives["ROBO43"].reduced_root == Path("/data/ROBO43/reduced")
    assert archives["T80S"].profile is PROFILES["t80cam"]


def test_read_header_merges_primary_and_extension_and_drops_history(tmp_path) -> None:
    primary = fits.PrimaryHDU()
    primary.header["TELESCOP"] = "T80"
    primary.header["OBJECT"] = "PRIMARY"
    ext = fits.ImageHDU(np.zeros((2, 2), dtype=np.int16))
    ext.header["OBJECT"] = "MC0087"
    ext.header["UNDEF"] = fits.card.Undefined()
    ext.header["HISTORY"] = "dropped"
    path = tmp_path / "x.fits.fz"
    fits.HDUList([primary, ext]).writeto(path)

    header = read_header(path)
    assert header["TELESCOP"] == "T80" and header["OBJECT"] == "MC0087"
    assert header["UNDEF"] is None
    assert "HISTORY" not in header and "COMMENT" not in header


def test_read_header_of_a_non_fits_file_raises(tmp_path) -> None:
    path = tmp_path / "bad.fits"
    path.write_text("this is not a FITS file")
    with pytest.raises(OSError, match="SIMPLE"):
        read_header(path)
