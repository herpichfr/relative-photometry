# 844 variable candidates on T80S 20251220 and the PSF-width guard (2026-10-08)

Investigation, test runs and a code change (merged into main as `d50019b`: commits `40b0287`, `482d067`; not pushed).
The production DB was changed only by the reprocess of night 20251220 at the end.

## Question

The forced-PSF night T80S 20251220 (MC0087, `night_id` 45, 26/27 frames, sharp PSF ~3.1 px) produced 844 per-night `variable`
detections; other MC0087 nights have 23-318 (20251219: 23). Was a high-amplitude variable added to the reference / comparison pool?

## Verdict

**No.** The cause is the per-frame PSF width: a point-PSF fit to blended or extended sources recovers more flux when the PSF is
broader, and the PSF width differs across the detector.

- No reference-pool effect:
  - none of the 844 is a comparison member on night 45;
  - the largest single-star weight share is 0.25 % of a tile ensemble;
  - the ensemble scatter is 0.13 % (median per tile);
  - the light curves follow the raw catalogue flux at r = 0.999;
  - the median amplitude is 28 %.
- PSF-width signature:
  - the 844 share a common mode (PC1 53 % of the variance) whose median profile follows the per-frame `psf_fwhm` at r = +0.85;
  - 87 % are flagged `blended` (33 % of all stars), with a median FWHM of 4.0 px against 2.2 px;
  - the rate is higher towards the left and bottom tiles;
  - on 20251219 (PSF ~4.7 px) the same stars are 10x less sensitive to the PSF width.
- Why 844 and not 23: the excess gate passes similar numbers on both nights (2554 vs 2952). The time-structure gate (von Neumann or
  Lomb-Scargle) passes 23 vs 844, because the 1220 residuals are coherent in time.
- The 12410 new objects of 20251220 are a separate effect:
  - ~10.1k are genuine fainter stars (deeper night);
  - ~2.3k are near-duplicates 1.0-1.6" from existing objects (match radius 1.0"), ~1000 of them in the top-left corner (tile 9)
    where the WCS sits ~0.9" off the object grid.
  - Not acted on.

## Test 1: fixed PSF stamp size (rejected)

The PSF stamp half-size is `hs = ceil(2.2*psf_fwhm)` (`scripts/psf/psfphot.py:343`), and on 1220 it steps from 7 to 8 at a PSF
width of 3.18 px. The night was re-fitted with `hs = 8` in every frame, through a wrapper that sets `h_override`, followed by
finalize and the relphot chain up to `search` (no DB load).

- The step in sources per fit disappeared (4.04 in every frame), so the override took effect.
- Variable candidates went from 844 to **978** (397 in common).
- The profile still follows the PSF width (r = +0.82), and the slope fell only from +0.38 to +0.30 per px.

The stamp step is therefore not the cause.

## Test 2: search guard, one PSF width per frame

A candidate whose light curve correlates with the per-frame `psf_fwhm` (from `psf_faint_zp.csv`) at |r| >= 0.5 is refitted
without the linear width term. If the residual no longer passes the candidate gates, the star is dropped.

| Night | Before | After |
|---|---|---|
| 1220 | 844 | 447 |
| 1219 | 23 | 23 |

The 447 left were still edge-weighted and still followed the PSF width.

PSFEx models were evaluated across the field (half-max area of the 4x-upsampled core). The local width differs by up to ~1 px from
the field centre, and at one corner it correlates only 0.36 with the global value.

## Test 3: search guard, local PSF width per tile (adopted)

Same guard, with the PSF width of the star's core tile: each frame's PSFEx model (`psf/psf_work/psfex/<stem>.psf`) evaluated at
the tile centres. A frame without a model falls back to `psf_fwhm`, shifted onto the local scale.

| Night | Before | After | Dropped |
|---|---|---|---|
| 1220 | 844 | 306 | 538 |
| 1219 | 23 | 23 | 0 |

- On 1220, every frame had a PSFEx model.
- The remaining 306 are still 89 % blended, but their profile follows the PSF width at only r = +0.61, and the edge excess is
  mostly gone (0.20 % vs 0.14 % of stars at the edges vs the inner tiles).
- Accepted cost (user decision):
  - catalogue-known variables among the candidates fell from 64 to 42;
  - LPV/SR: 30 to 19 (most likely artefacts anyway);
  - RR Lyrae, eclipsing and rotating: 28 to 18;
  - cause: 1220 spans only 1.0 h, so a monotonic RR Lyrae branch is indistinguishable from a monotonic PSF-width drift;
  - multinight period searches are not affected.
- An independent review found two defects, both fixed before the merge:
  - the guard re-admitted systematic-frame epochs;
  - the fallback frames used a different width scale.

## Code (main `d50019b`)

- `40b0287` `relphot search`, in `relphot.variables`:
  - new function `tile_seeing`; `frame_seeing` is kept as the fallback;
  - `compute_star_variability` gains a `seeing=` argument (per frame, or per tile and frame);
  - new settings `search.seeing_guard` (on) and `search.seeing_corr_threshold` (0.5);
  - new search-metrics columns `variability_seeing_corr` and `variability_seeing_excluded`, also stored in the detection `extra`.
- `482d067` `relphot db reload-search` also swaps a night's unvetted `variable` detections:
  - vetted ones are kept, using the same rule as for transits (`vetted_det_ids(kind=...)`);
  - no insert is made for objects with a vetted variable detection or a night review;
  - the object flags are refreshed in the same transaction.
- Tests: 936 passed (full suite).

## Production reprocess of 20251220

Unit `reprocess-20251220-seeing`, log `psf_rerun_logs/reprocess_20251220_seeing.log`.

1. Backup `relphot_20261008_2113.dump`.
2. Old search products moved to `/mnt/sto01/scratch/seeing_guard/T80S/20251220`.
3. `search`: 306 candidates.
4. `reload-search`: 842 unvetted variable detections replaced by 306, 2 CONFIRMED kept, transits unchanged (28 vetted).
5. `analyze --all --keep-vetted`: 1113 s, no errors.
6. Web and worker redeployed.

Night 45 now has 306 UNCONFIRMED and 2 CONFIRMED variable detections. The guard would have dropped both CONFIRMED stars, and they
remain only because they are vetted.

Not done:

- the multinight tie `mn_1104_1220_loose_psf` was not rerun;
- other nights keep their stored detections until a `search` followed by `reload-search`;
- the temporary test data (`/ssdsto1/data/mnt/fixhs_1220`, `/ssdsto1/data/mnt/seeing_guard_val`) was deleted after this report.
