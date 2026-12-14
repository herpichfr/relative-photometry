"""Tests for relphot.variables' Stage-6c variability search (compute_star_variability)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from relphot.config import Settings
from relphot.cotrend import compute_cbvs, detect_systematic_frames
from relphot.variables import compute_star_variability


class _FrameMeta:
    def __init__(self, bjd: float) -> None:
        self.bjd_tdb = bjd


class _FakeNight:
    def __init__(self, n_stars: int, n_frames: int, n_aper: int, bjd: np.ndarray) -> None:
        self.n_stars = n_stars
        self.n_frames = n_frames
        self.n_aper = n_aper
        self.frame_meta = [_FrameMeta(float(b)) for b in bjd]


class _FakeTileMap:
    def __init__(self, core_tile: np.ndarray, n_tiles: int | None = None) -> None:
        self.core_tile = core_tile
        if n_tiles is None:
            n_tiles = int(core_tile.max()) + 1 if core_tile.size else 0
        self.n_tiles = n_tiles


class _FakeComparisonResult:
    def __init__(self, mask: np.ndarray, mag: np.ndarray) -> None:
        self.mask = mask
        self.mag = mag


def _settings_with(**kwargs) -> Settings:
    settings = Settings()
    return replace(settings, search=replace(settings.search, **kwargs))


def _scenario(n_stars: int = 100, n_frames: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    cadence_d = 31.7 / 86400.0
    bjd = 2460930.5 + np.arange(n_frames) * cadence_d
    flux = 1.0 + rng.standard_normal((n_stars, n_frames)) * 0.004
    lc = flux[:, :, None]
    lc_err = np.full((n_stars, n_frames, 1), 0.004)
    epoch_ok = np.ones((n_stars, n_frames), dtype=bool)
    frame_kept = np.ones(n_frames, dtype=bool)
    star_best_aper = np.zeros(n_stars, dtype=np.int64)
    core_tile = np.zeros(n_stars, dtype=np.int64)
    mag = rng.uniform(12.0, 16.0, (n_stars, 1))
    night = _FakeNight(n_stars, n_frames, 1, bjd)
    tilemap = _FakeTileMap(core_tile)
    return night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, bjd, mag


def _run(
    night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, mask, mag,
    seeing=None, settings=None, systematic_frames=None,
):
    settings = Settings() if settings is None else settings
    comparison_result = _FakeComparisonResult(mask, mag)
    cotrend_result = compute_cbvs(tilemap, comparison_result, lc, frame_kept, settings.search)
    if systematic_frames is None:
        systematic_frames = detect_systematic_frames(
            tilemap, comparison_result, lc, frame_kept, settings.search
        )
    return compute_star_variability(
        night, tilemap, comparison_result, cotrend_result, lc, lc_err, epoch_ok, frame_kept,
        star_best_aper, systematic_frames, settings, seeing=seeing,
    )


def test_sinusoidal_variable_detected_with_correct_period() -> None:
    n_stars, n_comp, target = 100, 80, 99
    night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, bjd, mag = _scenario(
        n_stars=n_stars, seed=11
    )
    period_d = 1.5 / 24.0
    amplitude = 0.03
    lc[target, :, 0] += amplitude * np.sin(2.0 * np.pi * (bjd - bjd[0]) / period_d)

    mask = np.zeros((n_stars, 1), dtype=bool)
    mask[:n_comp, 0] = True
    result = _run(night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, mask, mag)

    assert result.searched[target]
    assert result.variable_candidate[target]
    assert result.variable_class[target] == "periodic"
    assert np.isfinite(result.ls_period_days[target])
    assert abs(result.ls_period_days[target] - period_d) / period_d < 0.1


def test_white_noise_star_not_flagged() -> None:
    n_stars, n_comp, target = 80, 60, 79
    night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, _bjd, mag = _scenario(
        n_stars=n_stars, seed=12
    )
    mask = np.zeros((n_stars, 1), dtype=bool)
    mask[:n_comp, 0] = True
    result = _run(night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, mask, mag)

    assert result.searched[target]
    assert not result.variable_candidate[target]
    assert result.variable_class[target] == "none"


def test_shared_systematic_epochs_excluded_from_variability() -> None:
    """A star whose only 'variability' is a shared glitch is not credited as a real variable."""
    n_stars, n_comp, target = 100, 80, 99
    night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, bjd, mag = _scenario(
        n_stars=n_stars, n_frames=400, seed=13
    )
    glitch = np.abs(bjd - bjd[200]) < (10 * 31.7 / 86400.0)
    # Every comparison star (and the target) share the same glitch.
    lc[:n_comp, glitch, 0] -= 0.02
    lc[target, glitch, 0] -= 0.02

    mask = np.zeros((n_stars, 1), dtype=bool)
    mask[:n_comp, 0] = True
    result = _run(night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, mask, mag)

    assert result.searched[target]
    # Whether or not the glitch alone crossed the excess threshold, it must
    # never be credited as a genuine variable once explained by a shared,
    # instrumental epoch.
    if result.excess[target] >= Settings().search.excess_rms_threshold:
        assert result.systematic_excluded[target] or not result.variable_candidate[target]


def test_eclipse_covering_20_percent_of_points_detected() -> None:
    """A dip covering only ~20% of points must not be missed by a MAD-blind rms.

    ``excess`` is deliberately defined as ``rms_std / floor`` (a plain std,
    not a MAD) for exactly this case: a MAD-based scatter is insensitive to
    an eclipse/dip affecting less than about half the points.
    """
    n_stars, n_comp, target = 100, 80, 99
    night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, bjd, mag = _scenario(
        n_stars=n_stars, seed=14
    )
    depth = 0.03
    in_eclipse = np.zeros(bjd.size, dtype=bool)
    in_eclipse[: bjd.size // 5] = True  # first 20% of points
    lc[target, in_eclipse, 0] -= depth

    mask = np.zeros((n_stars, 1), dtype=bool)
    mask[:n_comp, 0] = True
    result = _run(night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, mask, mag)

    assert result.searched[target]
    assert np.isfinite(result.rms_std[target]) and np.isfinite(result.rms_robust[target])
    assert result.excess[target] >= Settings().search.excess_rms_threshold
    assert result.variable_candidate[target]


def _seeing_series(bjd: np.ndarray, rng: np.random.Generator, smooth: bool) -> np.ndarray:
    """Per-frame seeing in pixels with unit-std scatter scaled to 0.3 px about 3.1 px."""
    if smooth:
        x = (bjd - bjd[0]) / (bjd[-1] - bjd[0])
        z = np.sin(2.0 * np.pi * (1.3 * x + 0.2)) + 0.5 * np.sin(2.0 * np.pi * (3.1 * x + 0.7))
    else:
        z = rng.standard_normal(bjd.size)
    z = (z - z.mean()) / z.std()
    return 3.1 + 0.3 * z


def _seeing_scenario(target_extra, seeing_smooth: bool, seed: int):
    n_stars, n_comp, target = 100, 80, 99
    night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, bjd, mag = _scenario(
        n_stars=n_stars, seed=seed
    )
    seeing = _seeing_series(bjd, np.random.default_rng(seed + 100), seeing_smooth)
    lc[target, :, 0] += target_extra(bjd, seeing)
    mask = np.zeros((n_stars, 1), dtype=bool)
    mask[:n_comp, 0] = True
    args = (night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, mask, mag)
    return args, seeing, target


def test_seeing_driven_star_dropped_with_guard() -> None:
    """LC = 1 + k (seeing - mean) + white noise is a candidate without the guard, not with it."""
    args, seeing, target = _seeing_scenario(
        lambda _bjd, s: 0.1 * (s - s.mean()), seeing_smooth=True, seed=21
    )
    base = _run(*args)
    assert base.variable_candidate[target]
    assert not base.seeing_excluded[target]
    assert np.isnan(base.seeing_corr[target])  # guard off: nothing computed

    guarded = _run(*args, seeing=seeing)
    assert guarded.seeing_corr[target] > Settings().search.seeing_corr_threshold
    assert guarded.seeing_excluded[target]
    assert not guarded.variable_candidate[target]
    assert guarded.variable_class[target] == "none"
    # the other stars are untouched: not candidates, so never tested
    assert not guarded.seeing_excluded[:99].any()

    off = _run(*args, seeing=seeing, settings=_settings_with(seeing_guard=False))
    assert off.variable_candidate[target]
    assert not off.seeing_excluded[target]


def test_variable_uncorrelated_with_seeing_stays_candidate() -> None:
    period_d = 1.5 / 24.0
    args, seeing, target = _seeing_scenario(
        lambda bjd, _s: 0.03 * np.sin(2.0 * np.pi * (bjd - bjd[0]) / period_d),
        seeing_smooth=False, seed=22,
    )
    result = _run(*args, seeing=seeing)
    assert result.variable_candidate[target]
    assert not result.seeing_excluded[target]
    assert np.isfinite(result.seeing_corr[target])
    assert abs(result.seeing_corr[target]) < Settings().search.seeing_corr_threshold


def test_variable_partly_correlated_with_seeing_stays_candidate() -> None:
    """A real variable that also tracks the seeing is tested, but its residual still passes."""
    period_d = 1.5 / 24.0
    args, seeing, target = _seeing_scenario(
        lambda bjd, s: (
            0.03 * np.sin(2.0 * np.pi * (bjd - bjd[0]) / period_d) + 0.05 * (s - s.mean())
        ),
        seeing_smooth=False, seed=23,
    )
    result = _run(*args, seeing=seeing)
    assert result.seeing_corr[target] >= Settings().search.seeing_corr_threshold
    assert not result.seeing_excluded[target]
    assert result.variable_candidate[target]


def _drift_seeing(bjd: np.ndarray, rng: np.random.Generator, jitter: float = 0.15) -> np.ndarray:
    """Monotonic seeing drift (3.6 -> 2.8 px over the night) plus frame-to-frame jitter."""
    x = (bjd - bjd[0]) / (bjd[-1] - bjd[0])
    return 3.6 - 0.8 * x + jitter * rng.standard_normal(bjd.size)


def _drift_scenario(target_extra, seed: int, jitter: float = 0.15):
    n_stars, n_comp, target = 100, 80, 99
    night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, bjd, mag = _scenario(
        n_stars=n_stars, seed=seed
    )
    seeing = _drift_seeing(bjd, np.random.default_rng(seed + 100), jitter)
    x = (bjd - bjd[0]) / (bjd[-1] - bjd[0])
    lc[target, :, 0] += target_extra(x, seeing)
    mask = np.zeros((n_stars, 1), dtype=bool)
    mask[:n_comp, 0] = True
    args = (night, tilemap, lc, lc_err, epoch_ok, frame_kept, star_best_aper, mask, mag)
    return args, seeing, target


def test_ramp_variable_with_monotonic_seeing_released(caplog) -> None:
    """A ramp tracks a monotonically drifting seeing (|r| high) but not through the seeing term."""
    args, seeing, target = _drift_scenario(lambda x, _s: 0.1 * (x - 0.5), seed=31)
    base = _run(*args)
    assert base.variable_candidate[target]

    with caplog.at_level("INFO", logger="relphot.variables"):
        guarded = _run(*args, seeing=seeing)
    assert abs(guarded.seeing_corr[target]) >= Settings().search.seeing_corr_threshold
    assert not guarded.seeing_excluded[target]
    assert guarded.variable_candidate[target]
    assert guarded.variable_class[target] != "none"
    assert "1 released" in caplog.text


def test_linear_in_seeing_star_excluded_with_drifting_seeing() -> None:
    """Flux linear in a drifting seeing (plus noise) has a significant seeing term: dropped."""
    args, seeing, target = _drift_scenario(lambda _x, s: 0.1 * (s - s.mean()), seed=32)
    base = _run(*args)
    assert base.variable_candidate[target]

    guarded = _run(*args, seeing=seeing)
    assert abs(guarded.seeing_corr[target]) >= Settings().search.seeing_corr_threshold
    assert guarded.seeing_excluded[target]
    assert not guarded.variable_candidate[target]
    assert guarded.variable_class[target] == "none"


def test_seeing_min_sigma_zero_restores_seeing_only_veto() -> None:
    """``seeing_min_sigma = 0`` releases nothing: the seeing-only retest absorbs a ramp."""
    args, seeing, target = _drift_scenario(lambda x, _s: 0.1 * (x - 0.5), seed=31, jitter=0.05)
    result = _run(*args, seeing=seeing, settings=_settings_with(seeing_min_sigma=0.0))
    assert abs(result.seeing_corr[target]) >= Settings().search.seeing_corr_threshold
    assert result.seeing_excluded[target]
    assert not result.variable_candidate[target]


def test_significant_seeing_term_retested_with_seeing_only_fit(monkeypatch) -> None:
    """A significant seeing term is removed with the constant + seeing fit's coefficient."""
    import relphot.variables as variables

    args, seeing, target = _drift_scenario(
        lambda x, s: 0.1 * (s - s.mean()) + 0.05 * (x - 0.5), seed=32
    )
    calls = []
    original = variables.fit_star_variability_metrics

    def recording(t, y, err, cbv_rows, settings):
        calls.append((np.array(t), np.array(y), np.array(err)))
        return original(t, y, err, cbv_rows, settings)

    monkeypatch.setattr(variables, "fit_star_variability_metrics", recording)
    result = _run(*args, seeing=seeing)
    assert abs(result.seeing_corr[target]) >= Settings().search.seeing_corr_threshold
    # the target is the last star: its candidate fit, then its seeing retest
    t, y, err = calls[-2]
    y_retest = calls[-1][1]
    s_c = seeing - seeing.mean()
    sw = 1.0 / err
    design = np.column_stack([np.ones_like(s_c), s_c])
    beta = np.linalg.lstsq(design * sw[:, None], y * sw, rcond=None)[0]
    np.testing.assert_allclose(y_retest, y - beta[1] * s_c, rtol=0, atol=1e-12)
    # not the coefficient of the constant + time + seeing fit
    c_joint, _sigma, _s_c = variables._seeing_coefficient(t, seeing, y, err)
    assert abs(c_joint - beta[1]) > 1e-3


def test_seeing_with_too_few_finite_frames_skips_guard() -> None:
    args, seeing, target = _seeing_scenario(
        lambda _bjd, s: 0.1 * (s - s.mean()), seeing_smooth=True, seed=21
    )
    seeing = seeing.copy()
    seeing[: seeing.size - 5] = np.nan
    result = _run(*args, seeing=seeing)
    assert result.variable_candidate[target]
    assert np.isnan(result.seeing_corr[target])
    assert not result.seeing_excluded[target]


def test_seeing_wrong_length_rejected() -> None:
    args, seeing, _target = _seeing_scenario(
        lambda _bjd, s: 0.1 * (s - s.mean()), seeing_smooth=True, seed=21
    )
    with pytest.raises(ValueError, match="seeing has shape"):
        _run(*args, seeing=seeing[:-1])


def _two_tile_scenario(seed: int):
    """Seeing-driven target in tile 0 of a two-tile map (tile 1 holds no stars)."""
    args, seeing, target = _seeing_scenario(
        lambda _bjd, s: 0.1 * (s - s.mean()), seeing_smooth=True, seed=seed
    )
    args = list(args)
    args[1] = _FakeTileMap(args[1].core_tile, n_tiles=2)
    noise = np.random.default_rng(seed + 200).standard_normal(seeing.size)
    unrelated = 3.1 + 0.3 * (noise - noise.mean()) / noise.std()
    return args, seeing, unrelated, target


def test_per_tile_seeing_uses_row_of_core_tile() -> None:
    """Only the target's tile row carries the seeing signal: dropped; another row: kept."""
    args, seeing, unrelated, target = _two_tile_scenario(seed=21)
    own_row = np.vstack([seeing, unrelated])  # core tile 0 carries the signal
    other_row = np.vstack([unrelated, seeing])  # the signal sits in tile 1, not the target's

    guarded = _run(*args, seeing=own_row)
    assert guarded.seeing_corr[target] > Settings().search.seeing_corr_threshold
    assert guarded.seeing_excluded[target]
    assert not guarded.variable_candidate[target]

    elsewhere = _run(*args, seeing=other_row)
    assert abs(elsewhere.seeing_corr[target]) < Settings().search.seeing_corr_threshold
    assert not elsewhere.seeing_excluded[target]
    assert elsewhere.variable_candidate[target]


def test_per_tile_seeing_matches_1d_when_rows_equal() -> None:
    args, seeing, _unrelated, target = _two_tile_scenario(seed=21)
    flat = _run(*args, seeing=seeing)
    tiled = _run(*args, seeing=np.vstack([seeing, seeing]))
    assert tiled.seeing_excluded[target] == flat.seeing_excluded[target]
    np.testing.assert_allclose(tiled.seeing_corr, flat.seeing_corr, equal_nan=True)


def test_seeing_wrong_2d_shape_rejected() -> None:
    args, seeing, _unrelated, _target = _two_tile_scenario(seed=21)
    with pytest.raises(ValueError, match="seeing has shape"):
        _run(*args, seeing=np.vstack([seeing, seeing, seeing]))  # 3 rows, 2 tiles
    with pytest.raises(ValueError, match="seeing has shape"):
        _run(*args, seeing=np.vstack([seeing, seeing])[:, :-1])  # one frame short
    with pytest.raises(ValueError, match="seeing has shape"):
        _run(*args, seeing=seeing[None, None, :])  # 3-D


def test_seeing_guard_skips_systematic_frames() -> None:
    """Epochs of flagged systematic frames do not dilute the seeing correlation of a candidate."""
    args, seeing, target = _seeing_scenario(
        lambda _bjd, s: 0.1 * (s - s.mean()), seeing_smooth=True, seed=21
    )
    lc = args[2]
    systematic = np.zeros(lc.shape[1], dtype=bool)
    systematic[100:130] = True
    lc[target, 100:130, 0] += 0.15
    result = _run(*args, seeing=seeing, systematic_frames=systematic)
    assert result.seeing_corr[target] > Settings().search.seeing_corr_threshold
    assert result.seeing_excluded[target]
    assert not result.variable_candidate[target]
