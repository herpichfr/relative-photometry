"""Advisory relaxation of PSF FLAGS bit 16 on unguided ROBO43 nights (relphot.flagrelax).

Covers: the unguided-night detection (telescope + measured drift), candidate/pool/tail selection and
light-curve masking with and without the relaxation, that every non-relaxed night selects exactly as
before, the ``flag_advisory`` column of the light-curve table, and the CLI chain on a saved night.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import make_synthetic_night

from relphot.cli import main
from relphot.comparison import select_comparison_pool, select_comparison_stars
from relphot.config import FlagRelaxSettings, Settings, load_settings
from relphot.eligibility import star_eligibility
from relphot.exceptions import ConfigError, TilingError
from relphot.flagrelax import (
    advisory_bits_text,
    drift_span_px,
    flags_clean,
    resolve_flag_relaxation,
)
from relphot.io import load_night, load_reference, save_lightcurve_table, save_night
from relphot.lightcurve import compute_light_curves
from relphot.reference import (
    build_references,
    select_candidates,
    select_reference_frames_and_stars,
)
from relphot.tails import tail_eligibility
from relphot.tiles import build_tilemap

HOT = 16  # PSF FLAGS bit 16: hot/dead/unstable pixel within 1 PSF FWHM
RELAXED = Settings(flag_relax=FlagRelaxSettings(active_bits=HOT))


def _night(telescope="ROBO43", drift_x=0.0, drift_y=0.0, n_stars=400, n_frames=30, seed=12,
           n_aper=1):
    """A synthetic night of ``telescope`` whose frames drift by ``drift_x`` / ``drift_y`` px."""
    night, _, _ = make_synthetic_night(
        n_stars=n_stars, n_frames=n_frames, seed=seed, n_aper=n_aper
    )
    ramp = np.linspace(0.0, 1.0, n_frames)[None, :]
    return replace(
        night,
        frame_meta=[replace(m, telescope=telescope) for m in night.frame_meta],
        frame_x=night.x[:, None] + drift_x * ramp,
        frame_y=night.y[:, None] + drift_y * ramp,
    )


def _hot_pixel_night(**kwargs):
    """Every star carries bit 16 in a third of the frames (what the unguided drift does)."""
    night = _night(**kwargs)
    flags = night.flags.copy()
    flags[:, ::3] |= HOT
    return replace(night, flags=flags)


# ---------------------------------------------------------------- settings


def test_flag_relax_defaults_toml_round_trip_and_validation(tmp_path) -> None:
    s = Settings().flag_relax
    assert (s.enabled, s.telescopes, s.unguided_drift_px, s.relax_bits) == (
        True, ("ROBO43",), 300.0, HOT
    )
    assert (s.active_bits, s.measured_drift_px) == (0, 0.0)

    path = tmp_path / "c.toml"
    path.write_text('[flag_relax]\nunguided_drift_px = 250\ntelescopes = ["ROBO43", "X"]\n')
    loaded = load_settings(path)
    assert loaded.flag_relax.unguided_drift_px == 250
    assert loaded.flag_relax.telescopes == ("ROBO43", "X")
    from relphot.config import settings_from_dict, settings_to_dict

    assert settings_from_dict(json.loads(json.dumps(settings_to_dict(RELAXED)))) == RELAXED

    for body in (
        "relax_bits = -1", "relax_bits = 256", "relax_bits = 1.5", "unguided_drift_px = -1",
        'telescopes = "ROBO43"',
    ):
        path.write_text(f"[flag_relax]\n{body}\n")
        with pytest.raises(ConfigError):
            load_settings(path)
    path.write_text("[flag_relax]\nnonsense = 1\n")
    with pytest.raises(ConfigError):
        load_settings(path)


# ---------------------------------------------------------------- flags_clean


def test_flags_clean_strict_is_exactly_flags_equal_zero_and_relaxed_ignores_only_its_bits() -> None:
    flags = np.array([0, HOT, 32, HOT | 32, 4, HOT | 4, -1, 128], dtype=np.int32)
    assert np.array_equal(flags_clean(flags, 0), flags == 0)
    assert np.array_equal(flags_clean(flags), flags == 0)
    assert flags_clean(flags, HOT).tolist() == [
        True, True, False, False, False, False, False, False
    ]
    assert flags_clean(flags, HOT | 4).tolist() == [
        True, True, False, False, True, True, False, False
    ]


# ---------------------------------------------------------------- unguided detection


@pytest.mark.parametrize(
    ("telescope", "dx", "dy", "applied"),
    [
        ("ROBO43", 380.4, 205.7, True),    # 20250909 (measured)
        ("ROBO43", 199.9, 146.4, False),   # 20250911 (measured): worked without relaxation
        ("ROBO43", 299.0, 0.0, False),
        ("ROBO43", 300.0, 0.0, True),      # the threshold itself is unguided
        ("ROBO43", 10.0, 320.0, True),     # either axis
        ("robo43", 400.0, 0.0, True),      # case-insensitive
        ("T80", 400.0, 0.0, False),        # T80S frames carry TELESCOP "T80": never relaxed
        ("T80S", 400.0, 400.0, False),
        ("", 400.0, 0.0, False),
    ],
)
def test_resolve_flag_relaxation_needs_the_telescope_and_the_drift(
    telescope, dx, dy, applied
) -> None:
    night = _night(telescope=telescope, drift_x=dx, drift_y=dy)
    assert drift_span_px(night) == pytest.approx(max(dx, dy))
    settings, info = resolve_flag_relaxation(night, Settings())
    assert info.applied is applied
    assert settings.flag_relax.active_bits == (HOT if applied else 0)
    if applied:
        assert settings.flag_relax.measured_drift_px == pytest.approx(max(dx, dy))
        assert info.bits == HOT
        assert "flag relaxation APPLIED" in info.summary()
    # nothing but the two resolved fields ever differs from the input settings
    assert replace(settings, flag_relax=Settings().flag_relax) == Settings()


def test_resolve_flag_relaxation_leaves_every_other_night_with_identical_settings() -> None:
    for telescope, drift in (("T80", 30.0), ("T80S", 400.0), ("ROBO43", 50.0)):
        night = _night(telescope=telescope, drift_x=drift)
        settings, info = resolve_flag_relaxation(night, Settings())
        assert not info.applied
        assert settings.flag_relax.active_bits == 0
        if telescope != "ROBO43":
            assert settings == Settings()  # a telescope that is not configured is not measured
        else:
            assert replace(settings, flag_relax=Settings().flag_relax) == Settings()


def test_resolve_flag_relaxation_switches_and_overwrites_a_hand_set_result(caplog) -> None:
    night = _night(drift_x=400.0)
    for cfg in (
        FlagRelaxSettings(enabled=False),
        FlagRelaxSettings(relax_bits=0),
        FlagRelaxSettings(telescopes=()),
        FlagRelaxSettings(telescopes=("T80",)),
    ):
        settings, info = resolve_flag_relaxation(night, replace(Settings(), flag_relax=cfg))
        assert not info.applied and settings.flag_relax.active_bits == 0
    # a hand-set active_bits does not survive on a guided night
    guided = _night(drift_x=10.0)
    settings, _ = resolve_flag_relaxation(guided, RELAXED)
    assert settings.flag_relax.active_bits == 0
    # a lower threshold and other bits are honoured; the application is logged as a warning
    custom = replace(
        Settings(), flag_relax=FlagRelaxSettings(unguided_drift_px=5.0, relax_bits=HOT | 8)
    )
    with caplog.at_level(logging.INFO, logger="relphot.flagrelax"):
        settings, info = resolve_flag_relaxation(guided, custom)
    assert settings.flag_relax.active_bits == HOT | 8
    assert any(
        r.levelno == logging.WARNING and "flag relaxation APPLIED" in r.getMessage()
        for r in caplog.records
    )
    assert advisory_bits_text(HOT | 8) == "PSF bit 8, hot-pixel proximity (PSF bit 16)"


# ---------------------------------------------------------------- reference candidates / pool


def test_candidates_strict_rule_is_unchanged_without_the_relaxation() -> None:
    night = _hot_pixel_night(drift_x=380.0)
    clean = _night(drift_x=380.0)
    vm = np.zeros(night.n_stars, dtype=bool)
    base = select_candidates(clean, vm, Settings(), aper=0)
    assert base.sum() > 100
    # every star has bit 16 somewhere: strict selects none, and nothing else changed
    assert select_candidates(night, vm, Settings(), aper=0).sum() == 0
    # default settings and an explicit strict relax config are the same selection
    explicit = replace(Settings(), flag_relax=FlagRelaxSettings(active_bits=0))
    assert np.array_equal(
        select_candidates(night, vm, explicit, aper=0), select_candidates(night, vm, Settings(), 0)
    )
    # a night with bit 16 in a few stars: exactly those stars drop out under the strict rule
    some = clean.flags.copy()
    some[5:15, 3] |= HOT
    got = select_candidates(replace(clean, flags=some), vm, Settings(), aper=0)
    want = base.copy()
    want[5:15] = False
    assert np.array_equal(got, want)


def test_candidates_relaxed_ignore_bit_16_only() -> None:
    night = _hot_pixel_night(drift_x=380.0)
    clean = _night(drift_x=380.0)
    vm = np.zeros(night.n_stars, dtype=bool)
    base = select_candidates(clean, vm, Settings(), aper=0)
    relaxed = select_candidates(night, vm, RELAXED, aper=0)
    assert np.array_equal(relaxed, base)
    # another bit still disqualifies, alone or with bit 16
    flags = night.flags.copy()
    flags[7, 1] |= 32
    flags[8, 2] |= 4
    flags[9, 3] = 128
    got = select_candidates(replace(night, flags=flags), vm, RELAXED, aper=0)
    want = base.copy()
    want[[7, 8, 9]] = False
    assert np.array_equal(got, want)


def test_comparison_pool_strict_unchanged_and_relaxed_ignores_bit_16() -> None:
    night = _hot_pixel_night(drift_x=380.0)
    clean = _night(drift_x=380.0)
    vm = np.zeros(night.n_stars, dtype=bool)
    base = select_comparison_pool(clean, vm, Settings(), 0)
    assert base.sum() > 100
    assert select_comparison_pool(night, vm, Settings(), 0).sum() == 0
    assert np.array_equal(select_comparison_pool(night, vm, RELAXED, 0), base)


def test_tail_screen_pool_follows_the_relaxation() -> None:
    clean = _night(n_stars=2000, n_frames=40, seed=3, n_aper=2, drift_x=380.0)
    flags = clean.flags.copy()
    flags[:, ::3] |= HOT
    night = replace(clean, flags=flags)
    base = tail_eligibility(clean, Settings().tails)
    assert base.enabled
    assert not tail_eligibility(night, Settings().tails).enabled  # strict: no neighbour is clean
    relaxed = tail_eligibility(night, Settings().tails, relax_bits=HOT)
    assert relaxed.enabled
    assert np.array_equal(relaxed.tailed, base.tailed)
    # star_eligibility hands the settings' bits to the tail screen
    assert not star_eligibility(night, Settings()).tails.enabled
    assert star_eligibility(night, RELAXED).tails.enabled


# ---------------------------------------------------------------- reference chain and light curves


def _chain(night, settings):
    vm = np.zeros(night.n_stars, dtype=bool)
    candidates = select_candidates(night, vm, settings, aper=0)
    tilemap = build_tilemap(night, candidates, settings)
    selection = select_reference_frames_and_stars(night, tilemap, candidates, settings, aper=0)
    reference = build_references(night, tilemap, selection, settings)
    comparison = select_comparison_stars(night, tilemap, reference, vm, settings)
    lc = compute_light_curves(night, tilemap, reference, comparison, settings)
    return candidates, tilemap, selection, reference, comparison, lc


def test_unguided_night_fails_strict_and_builds_a_reference_and_light_curves_relaxed() -> None:
    night = _hot_pixel_night(drift_x=380.0)
    vm = np.zeros(night.n_stars, dtype=bool)
    candidates = select_candidates(night, vm, Settings(), aper=0)
    with pytest.raises(TilingError):  # "reference candidates: 0": the production failure
        build_tilemap(night, candidates, Settings())

    _cand, _tilemap, selection, reference, _comp, lc = _chain(night, RELAXED)
    assert selection.frame_kept.all()
    assert np.isfinite(reference.R).all()
    hot = (night.flags & HOT) != 0
    assert hot.sum() > 0
    # the hot-pixel epochs are kept in the light curves, and finite
    assert lc.epoch_ok[hot].all()
    assert np.isfinite(lc.lc[..., 0][hot & lc.epoch_ok]).all()


def test_light_curve_mask_strict_is_bad_flag_mask_and_relaxed_frees_bit_16_only() -> None:
    night = _night(drift_x=10.0)  # a guided night with no bit 16 anywhere: the chain is the same
    flags = night.flags.copy()
    flags[10:14, 5:9] |= 4      # saturated: always bad
    flags[20:24, 5:9] |= HOT    # hot pixel: bad strict, advisory relaxed
    flags[30:34, 5:9] |= HOT | 4
    flags[40:44, 5:9] |= 2      # blended: never masked
    night = replace(night, flags=flags)
    vm = np.zeros(night.n_stars, dtype=bool)
    tail_off = replace(Settings().tails, enabled=False)

    strict = replace(Settings(), tails=tail_off)
    relaxed = replace(RELAXED, tails=tail_off)
    out = {}
    for name, settings in (("strict", strict), ("relaxed", relaxed)):
        candidates = select_candidates(night, vm, settings, aper=0)
        tilemap = build_tilemap(night, candidates, settings)
        selection = select_reference_frames_and_stars(night, tilemap, candidates, settings, 0)
        reference = build_references(night, tilemap, selection, settings)
        comparison = select_comparison_stars(night, tilemap, reference, vm, settings)
        out[name] = (
            reference,
            compute_light_curves(night, tilemap, reference, comparison, settings),
        )

    for name, (reference, lc) in out.items():
        # the strict formula, for every night that is not relaxed
        formula = reference.frame_kept[None, :] & (night.flags != -1) & ((night.flags & 252) == 0)
        if name == "relaxed":
            formula = (
                reference.frame_kept[None, :] & (night.flags != -1) & ((night.flags & 236) == 0)
            )
        assert np.array_equal(lc.epoch_ok, formula)
    strict_ok, relaxed_ok = out["strict"][1].epoch_ok, out["relaxed"][1].epoch_ok
    assert not strict_ok[20:24, 5:9].any() and relaxed_ok[20:24, 5:9].all()
    assert not strict_ok[10:14, 5:9].any() and not relaxed_ok[10:14, 5:9].any()
    assert not strict_ok[30:34, 5:9].any() and not relaxed_ok[30:34, 5:9].any()
    assert strict_ok[40:44, 5:9].all() and relaxed_ok[40:44, 5:9].all()
    # everywhere else both agree
    diff = strict_ok != relaxed_ok
    assert diff.sum() == 16 and diff[20:24, 5:9].all()


# ---------------------------------------------------------------- light-curve table, CLI


def test_light_curve_table_has_flag_advisory_only_for_a_relaxed_night(tmp_path) -> None:
    night = _hot_pixel_night(drift_x=380.0)
    _cand, tilemap, _sel, _ref, _comp, lc = _chain(night, RELAXED)
    best = np.zeros(night.n_stars, dtype=np.int64)

    path = save_lightcurve_table(night, tilemap, lc, best, RELAXED, tmp_path / "relaxed", "parquet")
    df = pd.read_parquet(path)
    assert "flag_advisory" in df.columns
    assert df["flag_advisory"].dtype == np.int16
    expected = night.flags[df["star_id"].to_numpy(), df["frame"].to_numpy()] & HOT
    assert np.array_equal(df["flag_advisory"].to_numpy(), expected)
    assert (df["flag_advisory"] == HOT).sum() > 0 and (df["flag_advisory"] == 0).sum() > 0

    strict_lc = _chain(_night(drift_x=10.0), Settings())[-1]
    path = save_lightcurve_table(
        _night(drift_x=10.0), tilemap, strict_lc, best, Settings(), tmp_path / "strict", "parquet"
    )
    assert "flag_advisory" not in pd.read_parquet(path).columns


def test_cli_reference_and_lightcurves_apply_the_relaxation_to_an_unguided_night(
    tmp_path, caplog
) -> None:
    night = _hot_pixel_night(drift_x=380.0, drift_y=200.0, n_stars=400, n_frames=30)
    night_npz = tmp_path / "night.npz"
    save_night(night, Settings(), night_npz)

    ref_npz = tmp_path / "ref.npz"
    with caplog.at_level(logging.WARNING, logger="relphot.flagrelax"):
        assert main(["reference", str(night_npz), "--out", str(ref_npz), "--aper", "0",
                     "--no-variables"]) == 0
    assert any("flag relaxation APPLIED" in r.getMessage() for r in caplog.records)
    _tilemap, _result, ref_settings = load_reference(ref_npz)
    assert ref_settings.flag_relax.active_bits == HOT
    assert ref_settings.flag_relax.measured_drift_px == pytest.approx(380.0)

    lc_stem = tmp_path / "lc" / "night_lc"
    lc_stem.parent.mkdir()
    assert main(["lightcurves", str(night_npz), str(ref_npz), "--out", str(lc_stem),
                 "--no-variables", "--no-plot", "--no-members", "--format", "parquet"]) == 0
    df = pd.read_parquet(tmp_path / "lc" / "night_lc_lightcurves.parquet")
    assert (df["flag_advisory"] == HOT).sum() > 0


def test_cli_guided_night_with_bit_16_everywhere_still_fails_strictly(tmp_path) -> None:
    night = _hot_pixel_night(drift_x=10.0)  # ROBO43, but guided: no relaxation
    night_npz = tmp_path / "night.npz"
    save_night(night, Settings(), night_npz)
    assert main(["reference", str(night_npz), "--out", str(tmp_path / "ref.npz"), "--aper", "0",
                 "--no-variables"]) == 1  # TilingError: no reference candidates
    loaded, _ = load_night(night_npz)
    assert loaded.n_frames == night.n_frames
