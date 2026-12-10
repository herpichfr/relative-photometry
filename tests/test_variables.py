"""Tests for relphot.variables: known-variable cross-match, entirely offline.

Every test injects a fake fetcher (or a fake ``_query_vizier``); none of them
touch the network or require astroquery.
"""

from __future__ import annotations

import logging
import sys
import types
from dataclasses import replace
from typing import ClassVar

import numpy as np
from astropy.table import Table

import relphot.variables as variables_mod
from relphot.config import Settings
from relphot.match import MatchedNight
from relphot.variables import _cache_path, fetch_known_variables, flag_known_variables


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


def test_disabled_flags_nothing(caplog) -> None:
    night = _minimal_night(np.array([10.0, 10.1]), np.array([-30.0, -30.1]))
    settings = replace(Settings(), variable=replace(Settings().variable, enabled=False))
    mask = flag_known_variables(night, settings)
    assert not mask.any()
    assert "disabled" in caplog.text.lower()


def test_fetcher_failure_flags_nothing_and_warns(caplog) -> None:
    night = _minimal_night(np.array([10.0, 10.1]), np.array([-30.0, -30.1]))
    settings = Settings()

    def bad_fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        raise RuntimeError("no network")

    mask = flag_known_variables(night, settings, fetcher=bad_fetcher)
    assert not mask.any()
    assert "failed" in caplog.text.lower()


def test_cross_match_flags_only_the_close_star() -> None:
    ra = np.array([10.0, 10.00003, 10.5])
    dec = np.array([-30.0, -30.00001, -30.2])
    night = _minimal_night(ra, dec)
    settings = Settings()

    def fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        return Table({"ra_deg": [10.00003], "dec_deg": [-30.00001]})

    mask = flag_known_variables(night, settings, fetcher=fetcher)
    assert mask.tolist() == [True, True, False]


def test_empty_fetch_result_flags_nothing() -> None:
    night = _minimal_night(np.array([10.0]), np.array([-30.0]))
    settings = Settings()

    def fetcher(_ra_c, _dec_c, _radius_deg, _settings):
        return Table(names=["ra_deg", "dec_deg"], dtype=[float, float])

    mask = flag_known_variables(night, settings, fetcher=fetcher)
    assert not mask.any()


def test_fetch_known_variables_caches_to_ecsv(tmp_path, monkeypatch) -> None:
    calls = {"n": 0}

    def fake_query(_catalog, _ra_c, _dec_c, _radius_deg, _vizier_kwargs):
        calls["n"] += 1
        return Table({"ra_deg": [10.0], "dec_deg": [-30.0]})

    monkeypatch.setattr(variables_mod, "_query_vizier", fake_query)
    settings = replace(
        Settings(),
        variable=replace(
            Settings().variable, cache_dir=str(tmp_path), catalogs=("TEST/CAT",), extra_catalogs=()
        ),
    )
    table1 = fetch_known_variables(10.0, -30.0, 0.1, settings)
    table2 = fetch_known_variables(10.0, -30.0, 0.1, settings)
    assert calls["n"] == 1  # second call was served from the cache
    assert len(table1) == 1
    assert len(table2) == 1
    assert len(list(tmp_path.glob("*.ecsv"))) == 1


class _FakeVizier:
    """Records query_region calls; returns ``reply`` (a list of tables, as astroquery does)."""

    calls: ClassVar[list] = []
    reply: ClassVar[list] = []

    def __init__(self, **_kwargs) -> None:
        pass

    def query_region(self, _centre, catalog=None, cache=True, **_geometry):
        _FakeVizier.calls.append((catalog, cache))
        return _FakeVizier.reply


def _install_fake_vizier(monkeypatch, reply: list) -> None:
    _FakeVizier.calls = []
    _FakeVizier.reply = reply
    pkg = types.ModuleType("astroquery")
    mod = types.ModuleType("astroquery.vizier")
    mod.Vizier = _FakeVizier
    pkg.vizier = mod
    monkeypatch.setitem(sys.modules, "astroquery", pkg)
    monkeypatch.setitem(sys.modules, "astroquery.vizier", mod)


def _cat_settings(tmp_path) -> Settings:
    return replace(
        Settings(),
        variable=replace(
            Settings().variable, cache_dir=str(tmp_path), catalogs=("TEST/CAT",), extra_catalogs=()
        ),
    )


def test_fetch_known_variables_empty_reply_warns_and_is_not_cached(
    tmp_path, monkeypatch, caplog
) -> None:
    _install_fake_vizier(monkeypatch, [])
    caplog.set_level(logging.WARNING)
    settings = _cat_settings(tmp_path)

    assert len(fetch_known_variables(10.0, -30.0, 0.1, settings)) == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("TEST/CAT" in m and "10.0000" in m and "-30.0000" in m for m in warnings)
    assert list(tmp_path.glob("*.ecsv")) == []

    fetch_known_variables(10.0, -30.0, 0.1, settings)
    # re-queried, and with astroquery's own cache off
    assert _FakeVizier.calls == [("TEST/CAT", False), ("TEST/CAT", False)]


def test_fetch_known_variables_non_empty_reply_is_cached(tmp_path, monkeypatch, caplog) -> None:
    _install_fake_vizier(monkeypatch, [Table({"RAJ2000": [10.0], "DEJ2000": [-30.0]})])
    caplog.set_level(logging.WARNING)
    settings = _cat_settings(tmp_path)

    assert len(fetch_known_variables(10.0, -30.0, 0.1, settings)) == 1
    assert len(fetch_known_variables(10.0, -30.0, 0.1, settings)) == 1
    assert _FakeVizier.calls == [("TEST/CAT", False)]
    assert len(list(tmp_path.glob("*.ecsv"))) == 1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_fetch_known_variables_header_only_cache_file_is_requeried(tmp_path, monkeypatch) -> None:
    _install_fake_vizier(monkeypatch, [Table({"RAJ2000": [10.0], "DEJ2000": [-30.0]})])
    settings = _cat_settings(tmp_path)
    stale = _cache_path(tmp_path, "TEST/CAT", 10.0, -30.0, 0.1)
    Table(names=["ra_deg", "dec_deg"], dtype=[np.float64, np.float64]).write(
        stale, format="ascii.ecsv"
    )

    assert len(fetch_known_variables(10.0, -30.0, 0.1, settings)) == 1
    assert len(_FakeVizier.calls) == 1
    assert len(Table.read(stale, format="ascii.ecsv")) == 1  # the stale file was replaced

