"""Tests for relphot.catalogs: cross-match against known variables, exoplanets, and Gaia neighbours.

Every test injects a fake fetcher; none touches the network or requires astroquery.
"""

from __future__ import annotations

import logging
import re
import sys
import types
from dataclasses import replace
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from astropy import units as u
from astropy.table import Table

from relphot.catalogs import (
    _angular_sep_deg,
    _cache_path,
    _cached,
    _gaia_chunks,
    _query_exoplanet_archive,
    _toi_box_where,
    compute_neighbour_dilution,
    fetch_gaia_neighbours,
    fetch_known_planets,
    fetch_known_variables_detailed,
    is_disqualifying_variable_type,
    match_known_planets,
    match_known_variables,
    propagate_gaia_positions,
)
from relphot.config import Settings
from relphot.match import MatchedNight


def _minimal_night(ra: np.ndarray, dec: np.ndarray) -> MatchedNight:
    n = ra.shape[0]
    return MatchedNight(
        ra=ra,
        dec=dec,
        x=np.zeros(n),
        y=np.zeros(n),
        frame_x=np.zeros((n, 1)),
        frame_y=np.zeros((n, 1)),
        flux=np.zeros((n, 1, 1)),
        fluxerr=np.zeros((n, 1, 1)),
        fwhm=np.zeros((n, 1), dtype=np.float32),
        snr=np.zeros((n, 1), dtype=np.float32),
        background=np.zeros((n, 1), dtype=np.float32),
        flags=np.zeros((n, 1), dtype=np.int32),
        presence=np.ones(n),
        frame_meta=[],
        reports=[],
        master_frame_index=0,
        n_stars_before_cut=n,
        n_stars_after_cut=n,
    )


def test_match_known_variables_keeps_name_type_period() -> None:
    ra = np.array([10.0, 10.00003, 10.5])
    dec = np.array([-30.0, -30.00001, -30.2])
    night = _minimal_night(ra, dec)
    settings = Settings()

    def fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        return Table({
            "ra_deg": [10.00003], "dec_deg": [-30.00001],
            "name": ["ASAS J1234"], "var_type": ["EA|ESD"], "period_days": [1.23],
        })

    result = match_known_variables(night, settings, fetcher=fetcher)
    assert result.matched.tolist() == [True, True, False]
    assert result.name[0] == "ASAS J1234"
    assert result.var_type[0] == "EA|ESD"
    assert result.period_days[0] == 1.23
    assert not result.matched[2]


def test_match_known_variables_merges_all_catalogue_entries() -> None:
    night = _minimal_night(np.array([10.0]), np.array([-30.0]))

    def fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        # Nearest entry is an unnamed Gaia class; a VSX entry sits slightly further.
        return Table({
            "ra_deg": [10.0, 10.0002], "dec_deg": [-30.0, -30.0],
            "name": ["0", "V1234 Sgr"], "var_type": ["SOLAR_LIKE", "EA"],
            "period_days": [np.nan, 2.5],
        })

    result = match_known_variables(night, Settings(), fetcher=fetcher)
    assert result.matched[0]
    assert result.name[0] == "V1234 Sgr"
    assert result.var_type[0] == "SOLAR_LIKE|EA"
    assert result.period_days[0] == 2.5


def test_match_known_variables_degrades_on_fetch_failure(caplog) -> None:
    night = _minimal_night(np.array([10.0]), np.array([-30.0]))
    settings = Settings()

    def bad_fetcher(*_a, **_k):
        raise RuntimeError("no network")

    result = match_known_variables(night, settings, fetcher=bad_fetcher)
    assert not result.matched.any()
    assert "failed" in caplog.text.lower()


def test_match_known_planets_keeps_period_depth_toi() -> None:
    ra = np.array([10.0, 10.00003, 10.5])
    dec = np.array([-30.0, -30.00001, -30.2])
    night = _minimal_night(ra, dec)
    settings = Settings()

    def fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        return Table({
            "ra_deg": [10.00003], "dec_deg": [-30.00001],
            "name": ["WASP-999 b"], "period_days": [3.4], "depth": [0.0116], "is_toi": [False],
        })

    result = match_known_planets(night, settings, fetcher=fetcher)
    assert result.matched.tolist() == [True, True, False]
    assert result.name[0] == "WASP-999 b"
    assert result.period_days[0] == 3.4
    assert result.depth[0] == 0.0116
    assert not result.is_toi[0]


def test_compute_neighbour_dilution_finds_nearest_other_source() -> None:
    ra = np.array([10.0, 10.5])
    dec = np.array([-30.0, -30.0])
    night = _minimal_night(ra, dec)
    settings = Settings()

    def gaia_fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        # Star 0 has a close, fainter neighbour 3 arcsec away; star 1 has none.
        return Table({
            "ra_deg": [10.0, 10.0 + 3.0 / 3600.0 / np.cos(np.radians(-30.0))],
            "dec_deg": [-30.0, -30.0],
            "gaia_id": ["1", "2"],
            "gmag": [15.0, 17.0],
        })

    result = compute_neighbour_dilution(night, settings, fetcher=gaia_fetcher)
    assert result.has_neighbour[0]
    assert not result.has_neighbour[1]
    assert 2.0 < result.neighbour_sep_arcsec[0] < 4.0
    ratio = 10.0 ** (-0.4 * (17.0 - 15.0))
    expected_depth = ratio / (1.0 + ratio)
    assert abs(result.max_dilutable_depth[0] - expected_depth) < 1e-6


def test_compute_neighbour_dilution_degrades_offline() -> None:
    night = _minimal_night(np.array([10.0]), np.array([-30.0]))
    settings = Settings()

    def bad_fetcher(*_a, **_k):
        raise RuntimeError("no network")

    result = compute_neighbour_dilution(night, settings, fetcher=bad_fetcher)
    assert not result.has_neighbour.any()


def test_propagate_gaia_positions_applies_linear_proper_motion() -> None:
    ra, dec = propagate_gaia_positions(
        np.array([10.0, 10.0, 359.9999, 0.0001, 5.0, 5.0]),
        np.array([60.0, 60.0, 0.0, 0.0, 89.9999, 5.0]),
        np.array([1000.0, np.nan, 1.0e5, -1.0e5, 100.0, 50.0]),
        np.array([-500.0, 300.0, 0.0, 0.0, 1.0e6, np.nan]),
        2026.0, 2016.0,
    )
    # known displacement: 1000 mas/yr * 10 yr = 2.7778e-3 deg, divided by cos(60 deg) in RA
    assert ra[0] == pytest.approx(10.0 + 1000.0 * 10.0 / 3.6e6 / 0.5, abs=1e-9)
    assert dec[0] == pytest.approx(60.0 - 500.0 * 10.0 / 3.6e6, abs=1e-9)
    # a non-finite proper motion in either component leaves the position unchanged
    assert (ra[1], dec[1]) == (10.0, 60.0)
    assert (ra[5], dec[5]) == (5.0, 5.0)
    # RA wraps in both directions
    assert ra[2] == pytest.approx(359.9999 + 1.0e5 * 10.0 / 3.6e6 - 360.0, abs=1e-9)
    assert ra[3] == pytest.approx(0.0001 - 1.0e5 * 10.0 / 3.6e6 + 360.0, abs=1e-9)
    assert np.all((ra >= 0.0) & (ra < 360.0))
    # Dec is clipped at the pole and RA stays finite there
    assert dec[4] == 90.0
    assert np.isfinite(ra[4])
    # zero time baseline: unchanged
    ra0, dec0 = propagate_gaia_positions(
        np.array([10.0]), np.array([60.0]), np.array([1000.0]), np.array([1000.0]), 2016.0, 2016.0
    )
    assert (ra0[0], dec0[0]) == (10.0, 60.0)


_WD_ID = "5617205933369326592"
_WD_COMPANION_ID = "5617205933363522560"


def _wd_night(jd_utc: list[float]) -> MatchedNight:
    """One star at the observed position of Gaia DR3 5617205933369326592 on 2021-10-17."""
    night = _minimal_night(np.array([107.80927]), np.array([-25.302995]))
    return replace(night, frame_meta=[SimpleNamespace(jd_utc=jd) for jd in jd_utc])


def _wd_gaia_fetcher(with_pm: bool):
    """The white dwarf and its common-proper-motion companion 1.44 arcsec away (J2016.0)."""
    def fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        table = Table({
            "ra_deg": [107.80948040098, 107.80903901589],
            "dec_deg": [-25.30330236911, -25.30326598728],
            "gaia_id": [_WD_ID, _WD_COMPANION_ID],
            "gmag": [14.45, 17.34],
        })
        if with_pm:
            table["pmra"] = [-110.059, -96.817]
            table["pmdec"] = [197.798, 191.703]
        return table

    return fetcher


def test_compute_neighbour_dilution_propagates_proper_motion_to_the_night_epoch(caplog) -> None:
    night = _wd_night([2459504.80, 2459504.84])  # 2021-10-17 ~07:40 UT, J2021.79
    with caplog.at_level("INFO", logger="relphot.catalogs"):
        result = compute_neighbour_dilution(night, Settings(), fetcher=_wd_gaia_fetcher(True))
    assert result.gaia_id[0] == _WD_ID
    assert result.has_neighbour[0]
    assert result.neighbour_sep_arcsec[0] == pytest.approx(1.4, abs=0.1)
    assert "propagated from J2016.0 to J2021.79" in caplog.text
    assert "2 of 2 sources with pm" in caplog.text


def test_compute_neighbour_dilution_without_pm_columns_matches_at_j2016(caplog) -> None:
    result = compute_neighbour_dilution(
        _wd_night([2459504.82]), Settings(), fetcher=_wd_gaia_fetcher(False)
    )
    # the unpropagated answer: the companion lies nearer the star than the white dwarf's
    # J2016.0 position
    assert result.gaia_id[0] == _WD_COMPANION_ID
    assert result.neighbour_sep_arcsec[0] == pytest.approx(1.44, abs=0.02)
    assert "not propagated" in caplog.text


def test_compute_neighbour_dilution_without_frame_times_matches_at_j2016(caplog) -> None:
    result = compute_neighbour_dilution(_wd_night([]), Settings(), fetcher=_wd_gaia_fetcher(True))
    assert result.gaia_id[0] == _WD_COMPANION_ID
    assert "not propagated" in caplog.text


def test_is_disqualifying_variable_type() -> None:
    settings = Settings()
    assert is_disqualifying_variable_type("EA|ESD", settings)
    assert is_disqualifying_variable_type("ECL", settings)
    assert is_disqualifying_variable_type("DSCT|GDOR|SXPHE", settings)
    assert not is_disqualifying_variable_type("SOLAR_LIKE", settings)
    assert not is_disqualifying_variable_type("ROT", settings)
    assert not is_disqualifying_variable_type("", settings)


def test_gaia_chunks_cover_the_cone() -> None:
    ra_c, dec_c, r = 79.5, -70.9, 1.05
    chunks = _gaia_chunks(ra_c, dec_c, r)
    assert all(side <= 0.3 + 1e-12 for _, _, side in chunks)
    assert len(chunks) < (2 * r / 0.3 + 1) ** 2

    grid = np.arange(-r, r + 1e-9, 0.05)
    for dy in grid:
        for dx in grid:
            if np.hypot(dx, dy) > r:
                continue
            ra_p, dec_p = ra_c + dx / np.cos(np.radians(dec_c)), dec_c + dy
            covered = False
            for ra_b, dec_b, side in chunks:
                cos_b = np.cos(np.radians(dec_b))
                d_dec = dec_p - dec_b
                d_ra = (ra_p - ra_b + 180.0) % 360.0 - 180.0
                if abs(d_dec) <= side / 2 + 1e-9 and abs(d_ra * cos_b) <= side / 2 + 0.01:
                    covered = True
                    break
            assert covered, (ra_p, dec_p)


class _FakeVizier:
    """Records constructor kwargs and query geometry; returns one table per call."""

    instances: ClassVar[list] = []
    calls: ClassVar[list] = []
    cache_flags: ClassVar[list] = []
    reply: ClassVar = None  # callable(call_index) -> list of tables, or an exception to raise

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        _FakeVizier.instances.append(kwargs)

    def query_region(self, centre, catalog=None, cache=True, **geometry):
        idx = len(_FakeVizier.calls)
        _FakeVizier.calls.append((centre, catalog, geometry))
        _FakeVizier.cache_flags.append(cache)
        return _FakeVizier.reply(idx)


def _gaia_reply_table() -> Table:
    # source 1 is a duplicate in every box (shared edge), 2 and 3 are in the cone, 9 is far away
    return Table(
        {
            "RA_ICRS": [79.5, 79.6, 79.5, 80.5],
            "DE_ICRS": [-70.9, -70.9, -71.0, -70.9],
            "Source": [1, 2, 3, 9],
            "Gmag": [15.0, 16.0, 17.0, 12.0],
            "pmRA": np.ma.MaskedArray([1.0, 2.0, 3.0, 4.0], mask=[False, False, True, False]),
            "pmDE": [-1.0, -2.0, -3.0, -4.0],
        }
    )


def _install_fake_vizier(monkeypatch, reply) -> None:
    _FakeVizier.instances = []
    _FakeVizier.calls = []
    _FakeVizier.cache_flags = []
    _FakeVizier.reply = reply
    pkg = types.ModuleType("astroquery")
    mod = types.ModuleType("astroquery.vizier")
    mod.Vizier = _FakeVizier
    pkg.vizier = mod
    monkeypatch.setitem(sys.modules, "astroquery", pkg)
    monkeypatch.setitem(sys.modules, "astroquery.vizier", mod)


def _gaia_settings(tmp_path) -> Settings:
    settings = Settings()
    return replace(settings, search=replace(settings.search, cache_dir=str(tmp_path)))


def test_fetch_gaia_neighbours_chunks_dedupes_and_uses_mirror(monkeypatch, tmp_path) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [_gaia_reply_table()])
    result = fetch_gaia_neighbours(79.5, -70.9, 0.2, _gaia_settings(tmp_path))

    assert _FakeVizier.instances and all(
        kw["vizier_server"] == "vizier.cfa.harvard.edu" for kw in _FakeVizier.instances
    )
    assert len(_FakeVizier.calls) == 4  # 0.4 deg cone -> 2x2 boxes of 0.2 deg
    for _c, _cat, geometry in _FakeVizier.calls:
        assert geometry["width"].to_value(u.deg) == pytest.approx(0.2 + 0.02)
        assert geometry["height"].to_value(u.deg) == pytest.approx(0.2 + 0.02)
    assert sorted(str(g) for g in result["gaia_id"]) == ["1", "2", "3"]
    assert len(result) == 3
    assert {"pmRA", "pmDE"} <= set(_FakeVizier.instances[0]["columns"])
    assert result["pmra"].dtype == np.float64
    assert result["pmdec"].dtype == np.float64
    pm = {
        str(g): (a, d)
        for g, a, d in zip(result["gaia_id"], result["pmra"], result["pmdec"], strict=True)
    }
    assert pm["2"] == (2.0, -2.0)
    assert np.isnan(pm["3"][0])  # masked pmRA -> NaN
    assert pm["3"][1] == -3.0
    assert [p.name for p in tmp_path.glob("*.ecsv")] == ["gaia_dr3_pm_79.5000_-70.9000_0.2000.ecsv"]


def test_fetch_gaia_neighbours_retries_a_failing_chunk(monkeypatch, tmp_path) -> None:
    def reply(idx):
        if idx < 2:
            raise RuntimeError("mirror timeout")
        return [_gaia_reply_table()]

    _install_fake_vizier(monkeypatch, reply)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    result = fetch_gaia_neighbours(79.5, -70.9, 0.2, _gaia_settings(tmp_path))

    assert len(_FakeVizier.calls) == 6  # first chunk: 3 attempts, then 3 more chunks
    first_centres = {(c.ra.deg, c.dec.deg) for c, _, _ in _FakeVizier.calls[:3]}
    assert len(first_centres) == 1
    assert len(result) == 3
    assert _FakeVizier.cache_flags and not any(_FakeVizier.cache_flags)  # never astroquery-cached


def test_fetch_gaia_neighbours_empty_reply_raises_and_is_not_cached(monkeypatch, tmp_path) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [])
    monkeypatch.setattr("time.sleep", lambda _s: None)
    with pytest.raises(RuntimeError, match="empty Gaia VizieR reply"):
        fetch_gaia_neighbours(79.5, -70.9, 0.2, _gaia_settings(tmp_path))
    assert list(tmp_path.glob("*.ecsv")) == []


def _write_cached_cone(tmp_path, ra_c: float, dec_c: float, radius_deg: float, rows: Table) -> None:
    name = f"gaia_dr3_pm_{ra_c:.4f}_{dec_c:.4f}_{radius_deg:.4f}.ecsv"
    rows.write(tmp_path / name, format="ascii.ecsv")


def test_superset_gaia_cache_is_cut_without_query(monkeypatch, tmp_path) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [])
    monkeypatch.setattr("time.sleep", lambda _s: None)
    # cached cone: centre (80, -70), r = 1.2; ids 1 and 2 lie inside the requested cone
    # (centre (80.05, -70.02), r = 1.0), id 3 lies inside the cached cone only
    _write_cached_cone(
        tmp_path, 80.0, -70.0, 1.2,
        Table({
            "ra_deg": [80.05, 80.3, 80.05], "dec_deg": [-70.02, -70.02, -68.92],
            "gaia_id": ["1", "2", "3"], "gmag": [15.0, 16.0, 17.0],
            "pmra": [1.0, 2.0, 3.0], "pmdec": [4.0, 5.0, 6.0],
        }),
    )
    result = fetch_gaia_neighbours(80.05, -70.02, 1.0, _gaia_settings(tmp_path))

    assert _FakeVizier.calls == []  # VizieR never queried
    assert sorted(str(g) for g in result["gaia_id"]) == ["1", "2"]
    assert sorted(float(v) for v in result["pmra"]) == [1.0, 2.0]
    assert (tmp_path / "gaia_dr3_pm_80.0500_-70.0200_1.0000.ecsv").is_file()


def test_superset_requires_containment(monkeypatch, tmp_path) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [_gaia_reply_table()])
    monkeypatch.setattr("time.sleep", lambda _s: None)
    # same radius as the request but a shifted centre: the cached cone does not contain it
    _write_cached_cone(
        tmp_path, 80.0, -70.0, 1.0,
        Table({"ra_deg": [80.05], "dec_deg": [-70.02], "gaia_id": ["1"], "gmag": [15.0]}),
    )
    fetch_gaia_neighbours(80.05, -70.02, 1.0, _gaia_settings(tmp_path))
    assert len(_FakeVizier.calls) > 0


def test_old_gaia_neighbours_cache_without_pm_is_never_read(monkeypatch, tmp_path) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [_gaia_reply_table()])
    monkeypatch.setattr("time.sleep", lambda _s: None)
    old = Table({"ra_deg": [80.05], "dec_deg": [-70.02], "gaia_id": ["1"], "gmag": [15.0]})
    # the exact key and a containing cone, both under the pre-proper-motion tag
    old.write(tmp_path / "gaia_neighbours_80.0500_-70.0200_1.0000.ecsv", format="ascii.ecsv")
    old.write(tmp_path / "gaia_neighbours_80.0000_-70.0000_1.2000.ecsv", format="ascii.ecsv")
    result = fetch_gaia_neighbours(80.05, -70.02, 1.0, _gaia_settings(tmp_path))
    assert len(_FakeVizier.calls) > 0  # VizieR queried: neither old file was used
    assert "pmra" in result.colnames
    assert (tmp_path / "gaia_dr3_pm_80.0500_-70.0200_1.0000.ecsv").is_file()


def test_empty_box_reply_is_retried(monkeypatch, tmp_path) -> None:
    def reply(idx):
        return [] if idx == 0 else [_gaia_reply_table()]

    _install_fake_vizier(monkeypatch, reply)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    result = fetch_gaia_neighbours(79.5, -70.9, 0.2, _gaia_settings(tmp_path))

    first = _FakeVizier.calls[0][0]
    same_box = [
        c for c, _, _ in _FakeVizier.calls if (c.ra.deg, c.dec.deg) == (first.ra.deg, first.dec.deg)
    ]
    assert len(same_box) == 2
    assert len(_FakeVizier.calls) == 5  # 4 boxes plus one retry
    assert sorted(str(g) for g in result["gaia_id"]) == ["1", "2", "3"]


def _box_index(centre, boxes) -> int:
    for i, (r, d, _s) in enumerate(boxes):
        if abs(centre.dec.deg - d) < 1e-9 and abs(centre.ra.deg - r) < 1e-9:
            return i
    raise AssertionError("query centre is not a box of the grid")


def _box_rows(box, n: int, seed: int) -> Table:
    ra_b, dec_b, side = box
    rng = np.random.default_rng(seed)
    half = side / 2.0
    return Table({
        "RA_ICRS": ra_b + rng.uniform(-half, half, n) / np.cos(np.radians(dec_b)),
        "DE_ICRS": dec_b + rng.uniform(-half, half, n),
        "Source": np.arange(n) + seed * 100000,
        "Gmag": np.full(n, 15.0),
        "pmRA": rng.uniform(-100.0, 100.0, n),
        "pmDE": rng.uniform(-100.0, 100.0, n),
    })


def _box_reply(boxes, short_box: int, short_calls: int):
    """Every box returns 200 rows; ``short_box`` returns 5 rows for its first ``short_calls``
    queries."""
    seen: dict[int, int] = {}

    def reply(_idx):
        i = _box_index(_FakeVizier.calls[-1][0], boxes)
        k = seen.get(i, 0)
        seen[i] = k + 1
        n = 5 if (i == short_box and k < short_calls) else 200
        return [_box_rows(boxes[i], n, seed=i)]

    return reply


_TRUNC_RA, _TRUNC_DEC, _TRUNC_R = 79.5, -70.9, 0.6


def _interior_box_index(boxes) -> int:
    # the box nearest the cone centre is always wholly inside the cone for this radius
    low = min(
        range(len(boxes)),
        key=lambda i: abs(boxes[i][1] - _TRUNC_DEC) + abs(boxes[i][0] - _TRUNC_RA),
    )
    r, d, s = boxes[low]
    assert _angular_sep_deg(_TRUNC_RA, _TRUNC_DEC, r, d) + s * np.sqrt(2.0) / 2.0 <= _TRUNC_R
    return low


def test_truncated_interior_box_raises_and_is_not_cached(monkeypatch, tmp_path) -> None:
    boxes = _gaia_chunks(_TRUNC_RA, _TRUNC_DEC, _TRUNC_R)
    low = _interior_box_index(boxes)
    _install_fake_vizier(monkeypatch, _box_reply(boxes, low, short_calls=10**6))
    monkeypatch.setattr("time.sleep", lambda _s: None)

    with pytest.raises(RuntimeError, match="truncated VizieR reply"):
        fetch_gaia_neighbours(_TRUNC_RA, _TRUNC_DEC, _TRUNC_R, _gaia_settings(tmp_path))
    low_queries = [c for c, _, _ in _FakeVizier.calls if _box_index(c, boxes) == low]
    assert len(low_queries) == 1 + 5  # initial query plus _GAIA_RETRIES re-queries
    assert list(tmp_path.glob("*.ecsv")) == []


def test_truncated_box_recovers(monkeypatch, tmp_path) -> None:
    boxes = _gaia_chunks(_TRUNC_RA, _TRUNC_DEC, _TRUNC_R)
    low = _interior_box_index(boxes)
    # short on the initial query and on the first re-query, normal from the second re-query
    _install_fake_vizier(monkeypatch, _box_reply(boxes, low, short_calls=2))
    monkeypatch.setattr("time.sleep", lambda _s: None)

    result = fetch_gaia_neighbours(_TRUNC_RA, _TRUNC_DEC, _TRUNC_R, _gaia_settings(tmp_path))
    low_queries = [c for c, _, _ in _FakeVizier.calls if _box_index(c, boxes) == low]
    assert len(low_queries) == 3
    assert len(result) > 200  # the recovered box contributes its full 200 rows
    assert len(list(tmp_path.glob("*.ecsv"))) == 1


# --- never cache an empty / failed catalogue reply -------------------------------------------


def _empty_radec() -> Table:
    return Table(names=["ra_deg", "dec_deg"], dtype=[np.float64, np.float64])


def test_cached_never_writes_an_empty_table(tmp_path) -> None:
    table = _cached(tmp_path, "tag", 1.0, 2.0, 0.5, _empty_radec)
    assert len(table) == 0
    assert list(tmp_path.glob("*.ecsv")) == []


def test_cached_writes_a_non_empty_table_and_serves_it(tmp_path) -> None:
    calls = []

    def fetch() -> Table:
        calls.append(1)
        return Table({"ra_deg": [1.0], "dec_deg": [2.0]})

    assert len(_cached(tmp_path, "tag", 1.0, 2.0, 0.5, fetch)) == 1
    assert len(_cached(tmp_path, "tag", 1.0, 2.0, 0.5, fetch)) == 1
    assert len(calls) == 1
    assert len(list(tmp_path.glob("*.ecsv"))) == 1


def test_cached_header_only_file_is_a_miss(tmp_path) -> None:
    path = _cache_path(tmp_path, "tag", 1.0, 2.0, 0.5)
    _empty_radec().write(path, format="ascii.ecsv")
    calls = []

    def fetch() -> Table:
        calls.append(1)
        return Table({"ra_deg": [1.0], "dec_deg": [2.0]})

    assert len(_cached(tmp_path, "tag", 1.0, 2.0, 0.5, fetch)) == 1
    assert len(calls) == 1  # the empty file did not satisfy the lookup
    assert len(_cached(tmp_path, "tag", 1.0, 2.0, 0.5, fetch)) == 1
    assert len(calls) == 1  # ... and was replaced by the real answer


def _variable_settings(tmp_path) -> Settings:
    settings = Settings()
    return replace(
        settings,
        search=replace(settings.search, cache_dir=str(tmp_path)),
        variable=replace(settings.variable, catalogs=("B/vsx/vsx",), extra_catalogs=()),
    )


def _vsx_reply() -> Table:
    return Table(
        {"RAJ2000": [10.0], "DEJ2000": [-30.0], "Name": ["V1"], "Type": ["EA"], "Period": [1.5]}
    )


def test_known_variables_empty_reply_warns_and_is_not_cached(
    monkeypatch, tmp_path, caplog
) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [])
    caplog.set_level(logging.WARNING)
    settings = _variable_settings(tmp_path)

    assert len(fetch_known_variables_detailed(10.0, -30.0, 0.2, settings)) == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("B/vsx/vsx" in m and "10.0000" in m and "-30.0000" in m for m in warnings)
    assert list(tmp_path.glob("*.ecsv")) == []

    fetch_known_variables_detailed(10.0, -30.0, 0.2, settings)
    assert len(_FakeVizier.calls) == 2  # the empty reply was not remembered
    assert _FakeVizier.cache_flags == [False, False]  # astroquery's own disk cache is off


def test_known_variables_non_empty_reply_is_cached(monkeypatch, tmp_path, caplog) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [_vsx_reply()])
    caplog.set_level(logging.WARNING)
    settings = _variable_settings(tmp_path)

    first = fetch_known_variables_detailed(10.0, -30.0, 0.2, settings)
    second = fetch_known_variables_detailed(10.0, -30.0, 0.2, settings)
    assert len(first) == 1
    assert len(second) == 1
    assert len(_FakeVizier.calls) == 1  # the second call was served from the ECSV cache
    assert _FakeVizier.cache_flags == [False]
    assert len(list(tmp_path.glob("*.ecsv"))) == 1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_known_variables_header_only_cache_file_is_requeried(monkeypatch, tmp_path) -> None:
    _install_fake_vizier(monkeypatch, lambda _i: [_vsx_reply()])
    settings = _variable_settings(tmp_path)
    stale = _cache_path(tmp_path, "varmeta_B/vsx/vsx", 10.0, -30.0, 0.2)
    Table(
        names=["ra_deg", "dec_deg", "name", "var_type", "period_days"],
        dtype=[np.float64, np.float64, str, str, np.float64],
    ).write(stale, format="ascii.ecsv")

    assert len(fetch_known_variables_detailed(10.0, -30.0, 0.2, settings)) == 1
    assert len(_FakeVizier.calls) == 1
    assert len(Table.read(stale, format="ascii.ecsv")) == 1  # the stale file was replaced


# --- NASA Exoplanet Archive: toi box query ---------------------------------------------------


class _FakeArchive:
    """Stands in for NasaExoplanetArchive; records the calls and returns canned tables."""

    criteria_calls: ClassVar[list] = []
    region_calls: ClassVar[list] = []
    toi_reply: ClassVar = None
    region_reply: ClassVar = None

    @classmethod
    def query_criteria(cls, **kwargs):
        cls.criteria_calls.append(kwargs)
        return cls.toi_reply

    @classmethod
    def query_region(cls, **kwargs):
        cls.region_calls.append(kwargs)
        return cls.region_reply


def _install_fake_archive(monkeypatch, toi_reply, region_reply) -> None:
    _FakeArchive.criteria_calls = []
    _FakeArchive.region_calls = []
    _FakeArchive.toi_reply = toi_reply
    _FakeArchive.region_reply = region_reply
    names = (
        "astroquery",
        "astroquery.ipac",
        "astroquery.ipac.nexsci",
        "astroquery.ipac.nexsci.nasa_exoplanet_archive",
    )
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[names[-1]].NasaExoplanetArchive = _FakeArchive


def _toi_reply() -> Table:
    # row 0 is inside the 1.04 deg cone around (118.41, -51.23); row 1 is inside the enclosing
    # dec/RA box but ~1.24 deg from the centre
    return Table(
        {
            "toi": ["101.01", "102.01"],
            "pl_orbper": [3.5, 7.0],
            "pl_trandep": [2500.0, 900.0],
            "ra": [118.5, 120.01],
            "dec": [-51.2, -50.5],
        }
    )


_PLANET_COLUMNS = ["ra_deg", "dec_deg", "name", "period_days", "depth", "is_toi"]


def test_toi_query_uses_a_box_criteria_query_and_cuts_the_cone_locally(monkeypatch) -> None:
    _install_fake_archive(monkeypatch, _toi_reply(), None)
    result = _query_exoplanet_archive("toi", 118.41, -51.23, 1.04)

    assert _FakeArchive.region_calls == []  # query_region needs an HTM column the toi table lacks
    (call,) = _FakeArchive.criteria_calls
    assert call["table"] == "toi"
    assert call["cache"] is False
    assert {"toi", "pl_orbper", "pl_trandep", "ra", "dec"} <= set(call["select"].split(","))
    assert "dec >= -52.270000" in call["where"]
    assert "dec <= -50.190000" in call["where"]
    assert result.colnames == _PLANET_COLUMNS
    assert result["name"].tolist() == ["TOI-101.01"]  # the box-corner row was cut
    assert result["period_days"].tolist() == [3.5]
    assert result["depth"][0] == pytest.approx(0.0025)  # ppm -> fraction
    assert result["is_toi"].tolist() == [True]


def test_toi_query_empty_reply_gives_the_empty_planet_table(monkeypatch) -> None:
    empty = Table(
        names=["toi", "pl_orbper", "pl_trandep", "ra", "dec"],
        dtype=[str, np.float64, np.float64, np.float64, np.float64],
    )
    _install_fake_archive(monkeypatch, empty, None)
    result = _query_exoplanet_archive("toi", 118.41, -51.23, 1.04)
    assert len(result) == 0
    assert result.colnames == _PLANET_COLUMNS


def test_pscomppars_query_still_uses_query_region(monkeypatch) -> None:
    region = Table(
        {
            "ra": [10.0], "dec": [-30.0], "pl_name": ["X b"], "pl_orbper": [3.0],
            "pl_rade": [10.0], "st_rad": [1.0],
        }
    )
    _install_fake_archive(monkeypatch, None, region)
    result = _query_exoplanet_archive("pscomppars", 10.0, -30.0, 0.5)

    assert _FakeArchive.criteria_calls == []
    assert _FakeArchive.region_calls == [
        {"table": "pscomppars", "coordinates": "10.0 -30.0", "radius": "0.5 deg"}
    ]
    assert result.colnames == _PLANET_COLUMNS
    assert result["name"].tolist() == ["X b"]
    assert result["is_toi"].tolist() == [False]


def test_fetch_known_planets_does_not_cache_empty_cones_and_does_not_warn(
    monkeypatch, tmp_path, caplog
) -> None:
    empty_toi = _toi_reply()[:0]
    _install_fake_archive(monkeypatch, empty_toi, Table())
    caplog.set_level(logging.WARNING)
    settings = _variable_settings(tmp_path)

    assert len(fetch_known_planets(118.41, -51.23, 1.04, settings)) == 0
    assert list(tmp_path.glob("*.ecsv")) == []
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]  # empty is normal


def test_fetch_known_planets_caches_a_non_empty_toi_cone(monkeypatch, tmp_path) -> None:
    _install_fake_archive(monkeypatch, _toi_reply(), Table())
    settings = _variable_settings(tmp_path)

    first = fetch_known_planets(118.41, -51.23, 1.04, settings)
    second = fetch_known_planets(118.41, -51.23, 1.04, settings)
    assert first["name"].tolist() == second["name"].tolist() == ["TOI-101.01"]
    assert len(_FakeArchive.criteria_calls) == 1  # toi served from the cache the second time
    assert len(_FakeArchive.region_calls) == 2  # the empty pscomppars cone is re-queried
    assert [p.name for p in tmp_path.glob("*.ecsv")] == [
        "planets_toi_118.4100_-51.2300_1.0400.ecsv"
    ]


def _ra_bounds(where: str) -> list[float]:
    return [float(v) for v in re.findall(r"ra\s*[<>]=\s*([0-9.]+)", where)]


def test_toi_box_where_widens_ra_by_the_cone_extent() -> None:
    where = _toi_box_where(118.41, -51.23, 1.04)
    half = np.degrees(np.arcsin(np.sin(np.radians(1.04)) / np.cos(np.radians(-51.23))))
    assert half > 1.04 / np.cos(np.radians(51.23)) * 0.99  # ~1.66 deg, not 1.04
    lo, hi = _ra_bounds(where)
    assert lo == pytest.approx(118.41 - half, abs=1e-4)
    assert hi == pytest.approx(118.41 + half, abs=1e-4)
    assert " or " not in where


def test_toi_box_where_wraps_through_ra_zero() -> None:
    where = _toi_box_where(0.5, 10.0, 2.0)
    assert "(ra >= " in where
    assert " or ra <= " in where
    lo, hi = _ra_bounds(where)
    assert lo > 300.0
    assert hi < 10.0


def test_toi_box_where_drops_the_ra_clause_at_a_pole() -> None:
    where = _toi_box_where(10.0, 89.5, 1.0)
    assert "ra " not in where
    assert "dec <= 90.000000" in where
