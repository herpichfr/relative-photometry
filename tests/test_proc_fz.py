"""Tests for scripts/storage/proc_fz.py on small synthetic T80S-like frames."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "storage" / "proc_fz.py"
_spec = importlib.util.spec_from_file_location("proc_fz", SCRIPT)
pz = importlib.util.module_from_spec(_spec)
sys.modules["proc_fz"] = pz
_spec.loader.exec_module(pz)

NX, NY, SIGMA = 512, 480, 5.0


def _header(extname: str, extra: int = 12, *, primary: bool = False) -> fits.Header:
    """Header with commentary/blank cards, EXTNAME and CHECKSUM/DATASUM mid-header."""
    hdr = fits.Header()
    for k in range(extra):
        hdr[f"KEY{k}"] = (k * 1.5, f"comment {k}")
    hdr["HISTORY"] = "made by test"
    hdr["COMMENT"] = "a comment card"
    hdr[""] = ""
    hdr["LABEL"] = "string value"
    hdr["EXTNAME"] = (extname, "extension name")
    hdr["CHECKSUM"] = "0" * 16
    hdr["DATASUM"] = "0"
    for k in range(extra):
        hdr[f"WCS{k}"] = (k + 0.25, "wcs-like")
    hdr["HISTORY"] = "tail history"
    if primary:
        hdr["PRIMKEY"] = 7
    return hdr


def make_frame(path: Path, *, seed: int = 0, empty_primary: bool = False) -> None:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:NY, :NX]
    sci = (1000 + 0.05 * xx + 0.02 * yy + rng.normal(0, SIGMA, (NY, NX))).astype("f4")
    sci[100:120, 50:80] = np.nan
    sci[200:203, :] = 0.0  # all-zero rows
    sci[300, ::7] = 0.0  # exact zeros inside a quantised row
    sci[400, :] = 7.0  # constant row
    sci[50, 50] = np.inf
    sci[60:70, 400:410] = 5.0e4
    err = (np.sqrt(np.abs(sci)) + rng.normal(0, 0.01, sci.shape)).astype("f4")
    err[np.isnan(sci)] = np.nan
    weight = np.ones((NY, NX), "f4")
    weight[:, 10] = 0.0
    dq = np.zeros((NY, NX), "i4")
    dq[10:20, 10:20] = 1 << 30
    dq[30, 30] = np.iinfo("i4").min
    dq[40:60, 40:60] = rng.integers(-(2**31), 2**31 - 1, (20, 20), dtype="i8").astype("i4")
    cat = fits.BinTableHDU.from_columns(
        [
            fits.Column("NUMBER", "J", array=np.arange(50, dtype="i4")),
            fits.Column("X", "D", array=np.where(np.arange(50) % 5 == 0, np.nan, np.arange(50.0))),
            fits.Column("FLUX", "E", array=rng.normal(size=50).astype("f4")),
            fits.Column("VEC", "5E", array=np.where(rng.random((50, 5)) < 0.2, np.nan, 1.5)),
            fits.Column("NAME", "8A", array=np.array([f"s{i}" for i in range(50)])),
        ],
        header=fits.Header([("CATSOFT", "photutils", "software"), ("EXTNAME", "CATALOG", "c")]),
    )
    cat.data["FLUX"][3] = np.nan
    flags = fits.BinTableHDU.from_columns(
        [
            fits.Column("BIT", "J", array=np.arange(4, dtype="i4")),
            fits.Column("NAME", "20A", array=np.array(["a", "b", "c", "d"])),
        ],
        name="CATFLAGS",
    )
    if empty_primary:
        prim = fits.PrimaryHDU(header=_header("PRIMEMPTY", primary=True))
        sci_hdu = fits.ImageHDU(sci, header=_header("SCI"))
        hdus = [prim, sci_hdu]
    else:
        prim = fits.PrimaryHDU(sci, header=_header("SCI", primary=True))
        hdus = [prim]
    for name, data in (("ERR", err), ("DQ", dq), ("WEIGHT", weight)):
        hdus.append(fits.ImageHDU(data, header=_header(name)))
    hdus += [cat, flags]
    fits.HDUList(hdus).writeto(path, checksum=True)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def card_list(path: Path, index: int) -> list[tuple]:
    with fits.open(path) as hdul:
        out = []
        for c in hdul[index].header.cards:
            if c.keyword in ("CHECKSUM", "DATASUM"):
                out.append((c.keyword, "<checksum>"))
            else:
                out.append((c.keyword, repr(c.value), c.comment))
        return out


@pytest.fixture
def night(tmp_path: Path) -> Path:
    d = tmp_path / "night"
    d.mkdir()
    return d


@pytest.fixture
def frame(night: Path) -> Path:
    path = night / "TOO-20250101-000001_proc.fits"
    make_frame(path)
    return path


def fz_of(path: Path) -> Path:
    return path.with_name(path.name + ".fz")


def test_compress_removes_original_and_verifies(frame: Path) -> None:
    size = frame.stat().st_size
    res = pz.compress_file(frame)
    assert res.status == pz.OK, res.reason
    assert not frame.exists()
    fz = fz_of(frame)
    assert fz.exists() and not Path(str(fz) + ".tmp").exists()
    assert res.orig_bytes == size and res.fz_bytes == fz.stat().st_size < size
    assert [p[0] for p in res.planes] == ["SCI", "ERR", "WEIGHT"]
    assert res.planes[0][1] < 0.3  # step ~ sigma/16 -> |d| <= ~0.5*step (bright rows more)
    with fits.open(fz) as hdul:
        assert isinstance(hdul[0], fits.PrimaryHDU) and hdul[0].header["NAXIS"] == 0
        assert [h.name for h in hdul][1:] == ["SCI", "ERR", "DQ", "WEIGHT", "CATALOG", "CATFLAGS"]
        assert all(isinstance(h, fits.CompImageHDU) for h in hdul[1:5])
        assert hdul[1].header["PFZPRIM"] is True
        raw = hdul[1]._bintable.header
        assert raw["ZCMPTYPE"] == "RICE_1" and raw["ZNAME3"] == "NOISEBIT" and raw["ZVAL3"] == 16
        assert raw["ZQUANTIZ"] == "SUBTRACTIVE_DITHER_2"
        assert hdul[3]._bintable.header["ZCMPTYPE"] == "RICE_1"  # DQ lossless
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with fits.open(fz, checksum=True, disable_image_compression=True) as hdul:
            assert all("CHECKSUM" in h.header for h in hdul)


def test_roundtrip_layout_headers_and_data(frame: Path, tmp_path: Path) -> None:
    ref = tmp_path / "ref.fits"
    ref.write_bytes(frame.read_bytes())
    assert pz.compress_file(frame).status == pz.OK
    res = pz.decompress_file(fz_of(frame))
    assert res.status == pz.OK, res.reason
    assert frame.exists() and not fz_of(frame).exists()
    assert frame.stat().st_size == ref.stat().st_size
    with fits.open(ref) as a, fits.open(frame) as b:
        assert len(a) == len(b) == 6
        assert isinstance(b[0], fits.PrimaryHDU) and b[0].name == "SCI"
        assert [type(h) for h in a] == [type(h) for h in b]
        for i in range(len(a)):
            assert list(a[i].header.keys()) == list(b[i].header.keys())
            assert card_list(ref, i) == card_list(frame, i)
        # ints and tables are bit-equal
        assert np.array_equal(a[2].data, b[2].data)
        for i in (4, 5):
            assert a[i].data.tobytes() == b[i].data.tobytes()
        # floats within the quantisation bound; masks, zeros, inf preserved
        for i in (0, 1, 3):
            x, y = a[i].data, b[i].data
            assert np.array_equal(np.isnan(x), np.isnan(y))
            assert np.array_equal(np.isinf(x), np.isinf(y))
            assert np.all(y[x == 0] == 0)
            fin = np.isfinite(x)
            tol = {0: 0.3, 1: 0.01, 3: 0.05}[i]
            assert np.abs(x[fin].astype("f8") - y[fin]).max() < tol
        assert np.array_equal(a[0].data[200:203], b[0].data[200:203])
        assert np.array_equal(a[0].data[400], b[0].data[400])  # constant row: lossless
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with fits.open(frame, checksum=True) as hdul:
            for h in hdul:
                _ = h.data


def test_decompress_keep_and_refuse_existing(frame: Path) -> None:
    assert pz.compress_file(frame).status == pz.OK
    fz = fz_of(frame)
    frame.write_bytes(b"precious")
    res = pz.decompress_file(fz)
    assert res.status == pz.FAIL and "overwrite" in res.reason
    assert frame.read_bytes() == b"precious" and fz.exists()
    frame.unlink()
    assert pz.decompress_file(fz, keep=True).status == pz.OK
    assert fz.exists() and frame.exists()


def test_empty_primary_layout(night: Path, tmp_path: Path) -> None:
    path = night / "TOO-20250101-000002_proc.fits"
    make_frame(path, empty_primary=True)
    ref = tmp_path / "ref.fits"
    ref.write_bytes(path.read_bytes())
    assert pz.compress_file(path).status == pz.OK
    with fits.open(fz_of(path)) as hdul:
        assert len(hdul) == 7 and hdul[0].header["NAXIS"] == 0
        assert "PFZPRIM" not in hdul[1].header
    assert pz.decompress_file(fz_of(path)).status == pz.OK
    for i in range(7):
        assert card_list(ref, i) == card_list(path, i)
        assert list(fits.getheader(ref, i).keys()) == list(fits.getheader(path, i).keys())


def test_symlink_refused_and_never_followed(night: Path) -> None:
    f = night / "TOO-20250101-000003_proc.fits"
    make_frame(f)
    (night / "psf").mkdir()
    link = night / "psf" / f.name
    link.symlink_to(Path("..") / f.name)
    res = pz.compress_file(link)
    assert res.status == pz.FAIL and "symlink" in res.reason
    assert link.is_symlink() and f.exists() and not fz_of(link).exists()
    # a directory run never enters psf/ and compresses only the real file
    assert pz.main(["compress", str(night), "--workers", "1"]) == 0
    assert not f.exists() and fz_of(f).exists()
    assert link.is_symlink()  # untouched (now dangling, as documented)
    assert not (night / "psf" / (f.name + ".fz")).exists()
    # a top-level symlink in a directory is reported SKIPPED, not followed
    other = night / "TOO-20250101-000004_proc.fits"
    make_frame(other)
    top = night / "TOO-20250101-000005_proc.fits"
    top.symlink_to(other.name)
    assert pz.main(["compress", str(night), "--workers", "1"]) == 0
    assert top.is_symlink() and fz_of(other).exists() and not fz_of(top).exists()


def test_hardlink_refused(night: Path, frame: Path) -> None:
    (night / "other_name.bin").hardlink_to(frame)
    res = pz.compress_file(frame)
    assert res.status == pz.FAIL and "hard-linked" in res.reason
    assert frame.exists() and not fz_of(frame).exists()


def test_bad_name_and_missing(night: Path) -> None:
    bad = night / "something.fits"
    make_frame(bad)
    assert pz.compress_file(bad).status == pz.FAIL
    assert bad.exists()
    res = pz.compress_file(night / "TOO-x_proc.fits")
    assert res.status == pz.FAIL and "not found" in res.reason


def test_leftover_fz_and_tmp_handling(frame: Path) -> None:
    fz = fz_of(frame)
    fz.write_bytes(b"truncated garbage")
    Path(str(fz) + ".tmp").write_bytes(b"stale")
    res = pz.compress_file(frame)
    assert res.status == pz.OK, res.reason
    assert not frame.exists() and not Path(str(fz) + ".tmp").exists()
    with fits.open(fz) as hdul:
        assert len(hdul) == 7
    again = pz.compress_file(frame)  # original gone, .fz present
    assert again.status == pz.SKIPPED
    assert fz.exists()


def test_dry_run_changes_nothing(frame: Path) -> None:
    before = md5(frame)
    res = pz.compress_file(frame, dry_run=True)
    assert res.status == pz.DRYRUN and res.orig_bytes == frame.stat().st_size
    assert md5(frame) == before and not fz_of(frame).exists()


def test_unsupported_scaled_image_refused(night: Path) -> None:
    path = night / "TOO-20250101-000006_proc.fits"
    # unsigned 16-bit data are stored with BZERO = 32768
    fits.PrimaryHDU(np.arange(100, dtype="u2").reshape(10, 10)).writeto(path)
    res = pz.compress_file(path)
    assert res.status == pz.FAIL and "scaling" in res.reason
    assert path.exists()


def _assert_untouched(frame: Path, digest: str) -> None:
    assert frame.exists() and md5(frame) == digest
    assert not fz_of(frame).exists() and not Path(str(fz_of(frame)) + ".tmp").exists()


def test_verification_failure_forced(frame: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    digest = md5(frame)

    def boom(*_a: object, **_k: object) -> None:
        raise pz.VerifyError("forced")

    monkeypatch.setattr(pz, "_verify_fz", boom)
    res = pz.compress_file(frame)
    assert res.status == pz.FAIL and "forced" in res.reason
    _assert_untouched(frame, digest)


def test_verification_catches_corrupt_integer_plane(
    frame: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = md5(frame)
    real = pz._build_comp

    def corrupt(data: np.ndarray, header: fits.Header, bitpix: int):
        if bitpix > 0:
            data = np.array(data)
            data[5, 5] ^= 1 << 20
        return real(data, header, bitpix)

    monkeypatch.setattr(pz, "_build_comp", corrupt)
    res = pz.compress_file(frame)
    assert res.status == pz.FAIL and "integer plane differs" in res.reason
    _assert_untouched(frame, digest)


def test_verification_catches_float_error_beyond_quantisation(
    frame: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = md5(frame)
    real = pz._build_comp

    def shifted(data: np.ndarray, header: fits.Header, bitpix: int):
        if bitpix == -32 and header["EXTNAME"] == "SCI":
            data = np.asarray(data) + np.float32(1.0)  # > 0.5 * ZSCALE (~0.31)
        return real(data, header, bitpix)

    monkeypatch.setattr(pz, "_build_comp", shifted)
    res = pz.compress_file(frame)
    assert res.status == pz.FAIL and ("exceeds" in res.reason or "zeros" in res.reason)
    _assert_untouched(frame, digest)


def test_verification_catches_changed_nan_mask(
    frame: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = md5(frame)
    real = pz._build_comp

    def nan_filled(data: np.ndarray, header: fits.Header, bitpix: int):
        if bitpix == -32 and header["EXTNAME"] == "ERR":
            data = np.nan_to_num(np.asarray(data), nan=3.0)
        return real(data, header, bitpix)

    monkeypatch.setattr(pz, "_build_comp", nan_filled)
    res = pz.compress_file(frame)
    assert res.status == pz.FAIL and "mask" in res.reason
    _assert_untouched(frame, digest)


def test_robust_fallback_bound_accepts_good_plane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # without per-tile ZSCALE the documented robust bound (0.25 sigma / 0.05 sigma) applies
    monkeypatch.setattr(pz, "_tile_info", lambda *_a, **_k: None)
    rng = np.random.default_rng(4)
    plane = (1000 + rng.normal(0, SIGMA, (64, 128))).astype("f4")
    plane[10, 10] = 0.0
    path = tmp_path / "plane.fz"
    comp = fits.CompImageHDU(
        plane, compression_type="RICE_1", quantize_level=16, quantize_method=2, dither_seed=-1
    )
    fits.HDUList([fits.PrimaryHDU(), comp]).writeto(path)
    with fits.open(path) as hdul:
        maxabs, rms = pz._check_float_plane("X", plane, hdul[1])
    assert 0 < maxabs < 0.25 * SIGMA and 0 < rms < 0.05 * SIGMA


def test_fallback_bound_rejects_large_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pz, "_tile_info", lambda *_a, **_k: None)
    rng = np.random.default_rng(3)
    plane = (1000 + rng.normal(0, SIGMA, (64, 128))).astype("f4")
    path = tmp_path / "plane.fz"
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.CompImageHDU(
                plane + np.float32(2.0),  # shifted copy plays the decoded data
                compression_type="RICE_1",
                quantize_level=16,
                quantize_method=2,
                dither_seed=-1,
            ),
        ]
    ).writeto(path)
    with fits.open(path) as hdul, pytest.raises(pz.VerifyError, match="fallback"):
        pz._check_float_plane("X", plane, hdul[1])


def test_free_space_refusal(frame: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    digest = md5(frame)

    class Usage:
        free = 1000

    monkeypatch.setattr(pz.shutil, "disk_usage", lambda _p: Usage)
    res = pz.compress_file(frame)
    assert res.status == pz.FAIL and "free space" in res.reason
    _assert_untouched(frame, digest)


def test_compress_is_deterministic(night: Path) -> None:
    a, b = night / "TOO-20250101-000007_proc.fits", night / "TOO-20250101-000008_proc.fits"
    make_frame(a)
    b.write_bytes(a.read_bytes())
    assert pz.compress_file(a).status == pz.OK and pz.compress_file(b).status == pz.OK
    assert pz.decompress_file(fz_of(a)).status == pz.OK
    assert pz.decompress_file(fz_of(b)).status == pz.OK
    with fits.open(a) as x, fits.open(b) as y:
        assert np.array_equal(x[0].data, y[0].data, equal_nan=True)


def test_cli_pool_log_and_exit_codes(night: Path, tmp_path: Path) -> None:
    files = [night / f"TOO-20250101-1000{k}_proc.fits" for k in range(2)]
    for k, f in enumerate(files):
        make_frame(f, seed=k)
    (night / "psf").mkdir()
    (night / "psf" / files[0].name).symlink_to(Path("..") / files[0].name)
    log = tmp_path / "run.tsv"
    cmd = [sys.executable, str(SCRIPT)]
    run = subprocess.run(
        [*cmd, "compress", "--workers", "2", "--log", str(log), str(night)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert all(fz_of(f).exists() and not f.exists() for f in files)
    lines = log.read_text().splitlines()
    assert lines[0].split("\t") == [
        "time", "path", "status", "orig_bytes", "fz_bytes", "seconds", "float_planes", "reason",
    ]  # fmt: skip
    rows = [ln.split("\t") for ln in lines[1:]]
    assert sorted(r[2] for r in rows) == ["OK", "OK"]
    assert all(r[6].startswith("SCI=") for r in rows)
    # second run: nothing left to compress, header not repeated, exit 0
    run = subprocess.run(
        [*cmd, "compress", "--log", str(log), str(night), str(files[0])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert sum(ln.startswith("time\t") for ln in log.read_text().splitlines()) == 1
    assert "SKIPPED" in run.stdout
    # decompress the directory
    run = subprocess.run(
        [*cmd, "decompress", "--workers", "2", str(night)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert all(f.exists() and not fz_of(f).exists() for f in files)
    # a missing path is a failure
    run = subprocess.run(
        [*cmd, "compress", str(night / "nope_proc.fits")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1 and "FAIL" in run.stdout


def test_original_modified_during_run_is_kept(frame: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = pz._verify_fz

    def verify_then_touch(src: Path, fz: Path, plans: list):
        out = real(src, fz, plans)
        with src.open("ab") as fh:  # a concurrent writer appends to the original
            fh.write(b"x")
        return out

    monkeypatch.setattr(pz, "_verify_fz", verify_then_touch)
    res = pz.compress_file(frame)
    assert res.status == pz.FAIL and "changed" in res.reason
    assert frame.exists() and not fz_of(frame).exists()
    assert not Path(str(fz_of(frame)) + ".tmp").exists()
