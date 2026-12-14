"""Tests for relphot.variables.frame_seeing (psf_faint_zp.csv, or the catalogue FWHM) and
tile_seeing (per-tile local FWHM from the PSFEx model of each frame)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from relphot.variables import frame_seeing, tile_seeing


def _night(files: list[Path], fwhm: list[float] | None = None) -> SimpleNamespace:
    fwhm = fwhm if fwhm is not None else [2.2] * len(files)
    metas = [SimpleNamespace(file=f, median_fwhm=w) for f, w in zip(files, fwhm, strict=True)]
    return SimpleNamespace(frame_meta=metas)


def _write_zp(directory: Path, rows: list[tuple[str, float]]) -> None:
    lines = ["stem,psf_fwhm,faintzp_a,faintzp_sigma,n_stars_used,fallback,status"]
    lines += [f"{stem},{fw},-0.2,0.05,50,0,ok" for stem, fw in rows]
    (directory / "psf_faint_zp.csv").write_text("\n".join(lines) + "\n")


def test_forced_night_reads_psf_fwhm_by_stem(tmp_path: Path) -> None:
    stems = ["TOO-20251221-045540", "TOO-20251221-045753", "TOO-20251221-050003"]
    _write_zp(tmp_path, [(stems[0], 3.1), (stems[1], 3.4), (stems[2], 2.9)])
    # frames listed in another order than the table; catalogue FWHM must be ignored
    files = [tmp_path / f"{s}_proc.fits" for s in (stems[2], stems[0], stems[1])]
    seeing = frame_seeing(_night(files, [9.0, 9.0, 9.0]), "forced")
    np.testing.assert_allclose(seeing, [2.9, 3.1, 3.4])


def test_forced_night_missing_stem_is_nan(tmp_path: Path) -> None:
    _write_zp(tmp_path, [("TOO-20251221-045540", 3.1)])
    files = [tmp_path / "TOO-20251221-045540_proc_forced_catalog.csv",
             tmp_path / "TOO-20251221-099999_proc.fits"]
    seeing = frame_seeing(_night(files), "forced")
    assert seeing[0] == 3.1
    assert np.isnan(seeing[1])


def test_forced_night_missing_or_unreadable_file_is_all_nan(tmp_path: Path) -> None:
    files = [tmp_path / "TOO-20251221-045540_proc.fits"]
    assert np.isnan(frame_seeing(_night(files), "forced")).all()  # no psf_faint_zp.csv
    (tmp_path / "psf_faint_zp.csv").write_bytes(b"\xff\xfe\x00garbage")
    assert np.isnan(frame_seeing(_night(files), "forced")).all()
    (tmp_path / "psf_faint_zp.csv").write_text("a,b\n1,2\n")  # no stem/psf_fwhm columns
    assert np.isnan(frame_seeing(_night(files), "forced")).all()


def test_forced_night_bad_values_are_nan(tmp_path: Path) -> None:
    _write_zp(tmp_path, [("TOO-20251221-000001", "nan"), ("TOO-20251221-000002", -1.0),
                         ("TOO-20251221-000003", "x")])
    files = [tmp_path / f"TOO-20251221-00000{k}_proc.fits" for k in (1, 2, 3)]
    assert np.isnan(frame_seeing(_night(files), "forced")).all()


def test_standard_night_uses_catalogue_fwhm(tmp_path: Path) -> None:
    files = [tmp_path / f"f{k}_proc.fits" for k in range(3)]
    seeing = frame_seeing(_night(files, [2.2, float("nan"), 0.0]), "standard")
    assert seeing[0] == 2.2
    assert np.isnan(seeing[1:]).all()
    # a standard night never reads psf_faint_zp.csv, even if one is present
    _write_zp(tmp_path, [("f0", 5.0)])
    assert frame_seeing(_night(files, [2.2, 2.3, 2.4]), "standard").tolist() == [2.2, 2.3, 2.4]


def test_unusable_frame_file_does_not_raise() -> None:
    night = SimpleNamespace(frame_meta=[SimpleNamespace(file=None, median_fwhm=2.0)])
    assert np.isnan(frame_seeing(night, "forced")).all()


_SIGMA0 = 1.3  # Gaussian sigma (pixels) of the synthetic PSF at the polynomial zero point
_SIGMA_SLOPE = 0.2  # d sigma / d xn
_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def _gaussian(sigma: float, size: int = 35) -> np.ndarray:
    c = size // 2
    yy, xx = np.mgrid[:size, :size]
    g = np.exp(-0.5 * ((xx - c) ** 2 + (yy - c) ** 2) / sigma**2)
    return g / g.sum()


def _write_psfex(path: Path, size: int = 35) -> None:
    """A PSFEx file (degree 1: basis 1, x, y) whose Gaussian sigma grows linearly with x."""
    eps = 0.01
    dg = (_gaussian(_SIGMA0 + eps, size) - _gaussian(_SIGMA0 - eps, size)) / (2.0 * eps)
    mask = np.stack([_gaussian(_SIGMA0, size), _SIGMA_SLOPE * dg, np.zeros((size, size))])
    nb = mask.shape[0]
    column = fits.Column(
        name="PSF_MASK", format=f"{mask.size}D", dim=f"({size},{size},{nb})", array=mask[None]
    )
    hdu = fits.BinTableHDU.from_columns([column])
    for key, value in {
        "PSF_SAMP": 1.0, "POLZERO1": 1000.0, "POLZERO2": 500.0, "POLSCAL1": 1000.0,
        "POLSCAL2": 500.0, "POLDEG1": 1, "PSF_FWHM": 3.0,
    }.items():
        hdu.header[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _tilemap() -> SimpleNamespace:
    """Three tiles in a row, centred at x = 250, 1000, 1750 (xn = -0.75, 0, +0.75)."""
    return SimpleNamespace(
        n_tiles=3,
        xmin=np.array([0.0, 750.0, 1500.0]), xmax=np.array([500.0, 1250.0, 2000.0]),
        ymin=np.zeros(3), ymax=np.full(3, 1000.0),
    )


def _psfex_path(directory: Path, stem: str) -> Path:
    return directory / "psf_work" / "psfex" / f"{stem}.psf"


def test_tile_seeing_follows_psf_width_across_tiles(tmp_path: Path) -> None:
    stems = ["f0", "f1"]
    for stem in stems:
        _write_psfex(_psfex_path(tmp_path, stem))
    files = [tmp_path / f"{s}_proc.fits" for s in stems]
    seeing = tile_seeing(_night(files, [9.0, 9.0]), _tilemap(), "forced")
    assert seeing.shape == (3, 2)
    assert np.isfinite(seeing).all()
    assert seeing[0, 0] < seeing[1, 0] < seeing[2, 0]
    centre = _FWHM_PER_SIGMA * _SIGMA0
    assert abs(seeing[1, 0] - centre) < 0.05 * centre
    for tile, xn in ((0, -0.75), (2, 0.75)):
        expected = _FWHM_PER_SIGMA * (_SIGMA0 + _SIGMA_SLOPE * xn)
        assert abs(seeing[tile, 0] - expected) < 0.08 * expected
    np.testing.assert_allclose(seeing[:, 0], seeing[:, 1])


def test_tile_seeing_missing_psfex_falls_back_to_frame_fwhm(tmp_path: Path) -> None:
    _write_psfex(_psfex_path(tmp_path, "f0"))
    _write_psfex(_psfex_path(tmp_path, "f2"))
    _write_zp(tmp_path, [("f1", 3.3)])
    files = [tmp_path / f"{s}_proc.fits" for s in ("f0", "f1", "f2")]
    seeing = tile_seeing(_night(files), _tilemap(), "forced")
    np.testing.assert_allclose(seeing[:, 1], 3.3)  # the frame without a .psf file
    assert not np.allclose(seeing[:, 0], 3.3)
    assert seeing[2, 0] > seeing[0, 0]
    # an unusable model (PSF_SAMP != 1) is treated like a missing one
    with fits.open(_psfex_path(tmp_path, "f2"), mode="update") as hdul:
        hdul[1].header["PSF_SAMP"] = 0.5
    seeing = tile_seeing(_night(files), _tilemap(), "forced")
    np.testing.assert_allclose(seeing[:, 1], 3.3)
    assert np.isnan(seeing[:, 2]).all()  # no psf_faint_zp.csv row for f2


def test_tile_seeing_no_files_is_all_nan(tmp_path: Path) -> None:
    files = [tmp_path / f"{s}_proc.fits" for s in ("f0", "f1")]
    seeing = tile_seeing(_night(files), _tilemap(), "forced")
    assert seeing.shape == (3, 2)
    assert np.isnan(seeing).all()
    # a corrupt model file does not raise either
    _psfex_path(tmp_path, "f0").parent.mkdir(parents=True)
    _psfex_path(tmp_path, "f0").write_bytes(b"not a fits file")
    assert np.isnan(tile_seeing(_night(files), _tilemap(), "forced")).all()


def test_tile_seeing_standard_night_broadcasts_catalogue_fwhm(tmp_path: Path) -> None:
    files = [tmp_path / f"f{k}_proc.fits" for k in range(3)]
    seeing = tile_seeing(_night(files, [2.2, float("nan"), 2.4]), _tilemap(), "standard")
    assert seeing.shape == (3, 3)
    np.testing.assert_allclose(seeing[:, 0], 2.2)
    assert np.isnan(seeing[:, 1]).all()
    np.testing.assert_allclose(seeing[:, 2], 2.4)


def test_tile_seeing_fallback_keeps_the_local_scale(tmp_path: Path) -> None:
    """A frame without a model gets its frame FWHM shifted by the tile's (local - frame) offset."""
    _write_psfex(_psfex_path(tmp_path, "f0"))
    _write_psfex(_psfex_path(tmp_path, "f2"))
    _write_zp(tmp_path, [("f0", 4.0), ("f1", 3.3), ("f2", 4.0)])
    files = [tmp_path / f"{s}_proc.fits" for s in ("f0", "f1", "f2")]
    seeing = tile_seeing(_night(files), _tilemap(), "forced")
    np.testing.assert_allclose(seeing[:, 1], seeing[:, 0] - 0.7)
