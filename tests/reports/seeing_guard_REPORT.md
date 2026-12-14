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

## Seeing veto with a time term, re-search of all veto nights (2026-12-14)

The guard above (`seeing_corr_threshold` 0.5) drops a star when |r(flux, PSF width)| >= 0.5 and the light curve, refit as
`flux = a + c s` with the seeing term removed, no longer passes the gates. That test cannot tell a real smooth variation from a
seeing coupling when the seeing itself is monotonic in time.

### Problem

- T80S 20250527 (`night_id` 72, TIC269071459): `psf_fwhm` falls from 7.6 to 6.0 px over the night (r with time -0.76), so any smooth ramp
  correlates with it.
- The search found 20 candidates and the old guard dropped all 20 (18 before the dead-column repair of 2026-12-12): 0 variable
  detections on the night.
- Three of the 20 are real variables: 384894 and 385504 (detections on 20250504 and 20250505) and 379147 (a known EA caught in
  an eclipse branch). The other 17 are seeing-coupled and correctly vetoed.
- The seeing-only refit does not remove the time trend, so a real ramp keeps its correlation with the seeing and is vetoed
  although its seeing term is insignificant (0.2-0.9 sigma on the three, against 3.0-10.8 sigma on the 17).
- Details: `tests/reports/TIC269071459_20250504_20250505_20250527_REPORT.md` (Variable candidates, night 72).

### Rule

- A star with |r| >= `seeing_corr_threshold` (0.5) is first fit jointly: `flux = a + b t_c + c (s - mean s)`, with `t_c` the time
  centred on the night.
- The error of `c` is scaled by `sqrt(max(1, chi2_red))`.
- The star is **released** (kept as a candidate, no retest) when |c| / sigma_c < `seeing_min_sigma` (2.0).
- Otherwise the previous seeing-only refit and retest run unchanged, and the star is dropped if the residual no longer passes the gates.
- The log line is now `N candidates dropped as PSF-width-correlated (|r| >= 0.50), M released (seeing term < 2.0 sigma)`.
- The rule only relaxes the veto: a star that survived before survives now.
- Limit: the time-seeing collinearity inflates the error of `c` (r -0.81 on 20250527: 1.7x), which lowers the power to veto.

### Code (main `9c15143`)

- `a5590b4` variability search: the seeing veto fits a time term and releases stars with an insignificant seeing coefficient.
- `e4aa0d9` variability search: a significant seeing term keeps the seeing-only retest.
- Files: `src/relphot/config.py` (new `SearchSettings.seeing_min_sigma` = 2.0), `src/relphot/variables.py` (`compute_star_variability`),
  `tests/test_variability_search.py`.

### Production re-search

Unit `relphot-veto-research`, 2026-12-14 09:07 to `PIPELINE_DONE` 15:36 (about 6.5 h), script `/mnt/sto01/T80S/reduced/run_veto_research.sh`, log
`/mnt/sto01/T80S/reduced/run_veto_20261214_0907.log`. DB backups `relphot_20261214_0908.dump` (before) and `relphot_20261214_1520.dump` (after). The old outputs of each night are in
`<night>/relphot/lc/pre_veto_20261214`. Per night: `relphot search` (three nights in parallel, ROBO43 with `--snr-threshold 5.0`), then `relphot db reload-search`, then one `relphot db analyze --all --keep-vetted`; vetted detections, transit shapes and reviews are fingerprinted before and after.

- Selection: 61 nights had vetoes in their previous search log. Eight with 0 drops were skipped (`night_id` 3, 5, 6, 8, 40, 44, 50, 52);
  night 72 had been re-searched on 2026-12-12 (3 variable detections, 0 before). That leaves 52 nights: 51 T80S and ROBO43 20250909.
- Failures: 0.
- Transit candidate sets: identical on 52 of 52.
- Vetted detections (3751), transit shapes (3202) and night reviews (3452): unchanged.
- Planet `catalog_match` rows: 6 -> 6.
- DB `variable` detections: 3587 -> 3801 (+214).
- `variability_candidate` (search tables, sum over the 52 nights): 3464 -> 3728 (+264).
- Known-variable matches: unchanged on every night.
- Search log lines, summed over the 52 nights: **2586 candidates dropped, 498 released**.

Totals checked against the table below: dropped 2586, released 498, candidates 3464 -> 3728, seeing-excluded 2850 -> 2586.

- On every row the gain in candidates equals the fall in seeing-excluded stars (checked on all 52 rows), and the new seeing-excluded count
  equals the `dropped` of the log line.
- `released` exceeds the gain on 36 rows (498 released, +264 candidates). Because the gain equals the fall in seeing-excluded stars on every row,
  every released star that the old rule dropped is now a candidate; the other 234 released stars are most likely ones that the old seeing-only
  retest had kept anyway (inferred from the arithmetic, not checked per star), so releasing them changes nothing.
- The largest changes: 20211016 (`night_id` 45: 729 dropped, 76 released, candidates 163 -> 230), 20251220 (`night_id` 23: 585 dropped,
  19 released, 378 -> 396), 20251206 (568 dropped, 4 released), 20251118 (115 dropped, 119 released, 86 -> 191), 20260101 (199 dropped, 15 released).
- 49 of the 52 nights still have dropped stars, 41 have released stars.
- The 20251220 numbers are not comparable with the 306 candidates quoted above (2026-10-08): the search has changed since then (not traced).

| Night | night_id | Tel | Dropped | Released | Stars | Candidates (old -> new) | Seeing-excluded (old -> new) | Known variables (old -> new) | Transit candidate set |
|---|---|---|---|---|---|---|---|---|---|
| 20211016 | 45 | T80S | 729 | 76 | 31441 | 163 -> 230 | 796 -> 729 | 1218 -> 1218 | identical |
| 20250407 | 46 | T80S | 1 | 0 | 28172 | 13 -> 13 | 1 -> 1 | 1045 -> 1045 | identical |
| 20250418 | 48 | T80S | 0 | 6 | 35691 | 2 -> 8 | 6 -> 0 | 1120 -> 1120 | identical |
| 20250421 | 51 | T80S | 2 | 3 | 9489 | 5 -> 5 | 2 -> 2 | 230 -> 230 | identical |
| 20250426 | 54 | T80S | 11 | 0 | 37299 | 17 -> 17 | 11 -> 11 | 1124 -> 1124 | identical |
| 20250427 | 57 | T80S | 3 | 3 | 11185 | 5 -> 6 | 4 -> 3 | 243 -> 243 | identical |
| 20250429 | 58 | T80S | 4 | 4 | 10421 | 2 -> 5 | 7 -> 4 | 229 -> 229 | identical |
| 20250501 | 60 | T80S | 5 | 1 | 12463 | 5 -> 6 | 6 -> 5 | 334 -> 334 | identical |
| 20250502 | 62 | T80S | 7 | 7 | 11624 | 6 -> 8 | 9 -> 7 | 329 -> 329 | identical |
| 20250504 | 64 | T80S | 15 | 0 | 19235 | 12 -> 12 | 15 -> 15 | 461 -> 461 | identical |
| 20250505 | 66 | T80S | 2 | 0 | 19546 | 10 -> 10 | 2 -> 2 | 464 -> 464 | identical |
| 20250506 | 68 | T80S | 6 | 1 | 9993 | 11 -> 11 | 6 -> 6 | 319 -> 319 | identical |
| 20250519 | 70 | T80S | 7 | 0 | 12364 | 8 -> 8 | 7 -> 7 | 329 -> 329 | identical |
| 20250610 | 1 | T80S | 1 | 1 | 2136 | 1 -> 2 | 2 -> 1 | 56 -> 56 | identical |
| 20250629 | 2 | T80S | 3 | 0 | 4081 | 6 -> 6 | 3 -> 3 | 88 -> 88 | identical |
| 20250909 | 4 | ROBO43 | 5 | 0 | 257 | 14 -> 14 | 5 -> 5 | 10 -> 10 | identical |
| 20251105 | 7 | T80S | 1 | 3 | 87643 | 26 -> 27 | 2 -> 1 | 2728 -> 2728 | identical |
| 20251107 | 9 | T80S | 17 | 0 | 189500 | 140 -> 140 | 17 -> 17 | 3522 -> 3522 | identical |
| 20251112 | 10 | T80S | 5 | 2 | 165644 | 20 -> 21 | 6 -> 5 | 3283 -> 3283 | identical |
| 20251118 | 11 | T80S | 115 | 119 | 158181 | 86 -> 191 | 220 -> 115 | 3242 -> 3242 | identical |
| 20251130 | 12 | T80S | 2 | 3 | 142962 | 10 -> 10 | 2 -> 2 | 3062 -> 3062 | identical |
| 20251201 | 13 | T80S | 2 | 2 | 122773 | 38 -> 38 | 2 -> 2 | 2976 -> 2976 | identical |
| 20251204 | 14 | T80S | 2 | 0 | 89058 | 24 -> 24 | 2 -> 2 | 2744 -> 2744 | identical |
| 20251206 | 15 | T80S | 568 | 4 | 124049 | 54 -> 57 | 571 -> 568 | 2955 -> 2955 | identical |
| 20251207 | 16 | T80S | 9 | 2 | 194795 | 124 -> 124 | 9 -> 9 | 3523 -> 3523 | identical |
| 20251208 | 17 | T80S | 25 | 12 | 144011 | 66 -> 69 | 28 -> 25 | 3087 -> 3087 | identical |
| 20251209 | 18 | T80S | 2 | 9 | 142014 | 61 -> 63 | 4 -> 2 | 3079 -> 3079 | identical |
| 20251210 | 19 | T80S | 7 | 9 | 159077 | 60 -> 61 | 8 -> 7 | 3209 -> 3209 | identical |
| 20251211 | 20 | T80S | 5 | 21 | 164837 | 120 -> 121 | 6 -> 5 | 3266 -> 3266 | identical |
| 20251218 | 21 | T80S | 3 | 2 | 177601 | 38 -> 38 | 3 -> 3 | 3461 -> 3461 | identical |
| 20251219 | 22 | T80S | 3 | 2 | 143082 | 37 -> 38 | 4 -> 3 | 3066 -> 3066 | identical |
| 20251220 | 23 | T80S | 585 | 19 | 201406 | 378 -> 396 | 603 -> 585 | 3705 -> 3705 | identical |
| 20251222 | 24 | T80S | 18 | 14 | 216861 | 127 -> 127 | 18 -> 18 | 3882 -> 3882 | identical |
| 20251224 | 25 | T80S | 14 | 10 | 233419 | 223 -> 226 | 17 -> 14 | 4027 -> 4027 | identical |
| 20251225 | 26 | T80S | 4 | 3 | 140401 | 66 -> 67 | 5 -> 4 | 3061 -> 3061 | identical |
| 20251226 | 27 | T80S | 130 | 25 | 230069 | 518 -> 521 | 133 -> 130 | 3975 -> 3975 | identical |
| 20251227 | 28 | T80S | 3 | 0 | 166218 | 23 -> 23 | 3 -> 3 | 3273 -> 3273 | identical |
| 20251228 | 29 | T80S | 6 | 0 | 175214 | 64 -> 64 | 6 -> 6 | 3396 -> 3396 | identical |
| 20251229 | 30 | T80S | 8 | 10 | 136773 | 70 -> 73 | 11 -> 8 | 3025 -> 3025 | identical |
| 20251230 | 31 | T80S | 1 | 3 | 112089 | 49 -> 49 | 1 -> 1 | 2870 -> 2870 | identical |
| 20251231 | 32 | T80S | 2 | 6 | 84361 | 39 -> 40 | 3 -> 2 | 2694 -> 2694 | identical |
| 20260101 | 33 | T80S | 199 | 15 | 93856 | 214 -> 227 | 212 -> 199 | 2783 -> 2783 | identical |
| 20260102 | 34 | T80S | 2 | 5 | 107194 | 48 -> 50 | 4 -> 2 | 2854 -> 2854 | identical |
| 20260103 | 36 | T80S | 0 | 1 | 85940 | 15 -> 16 | 1 -> 0 | 2718 -> 2718 | identical |
| 20260104 | 37 | T80S | 5 | 14 | 122127 | 55 -> 56 | 6 -> 5 | 2937 -> 2937 | identical |
| 20260105 | 38 | T80S | 9 | 7 | 141254 | 99 -> 101 | 11 -> 9 | 3053 -> 3053 | identical |
| 20260106 | 39 | T80S | 12 | 18 | 176083 | 115 -> 116 | 13 -> 12 | 3323 -> 3323 | identical |
| 20260108 | 41 | T80S | 0 | 15 | 151959 | 37 -> 38 | 1 -> 0 | 3135 -> 3135 | identical |
| 20260109 | 42 | T80S | 15 | 20 | 196137 | 79 -> 82 | 18 -> 15 | 3536 -> 3536 | identical |
| 20260117 | 35 | T80S | 3 | 7 | 165068 | 13 -> 17 | 7 -> 3 | 3288 -> 3288 | identical |
| 20260119 | 43 | T80S | 1 | 3 | 152635 | 11 -> 14 | 4 -> 1 | 3175 -> 3175 | identical |
| 20260120 | 56 | T80S | 2 | 11 | 151156 | 37 -> 42 | 7 -> 2 | 3166 -> 3166 | identical |

Night 72 (20250527, `night_id` 72) is not in the table (re-searched on 2026-12-12): 20 candidates, 17 dropped, 3 released.

Not done:

- the candidate sets were compared by object id only (identical on all 52 nights); no individual candidate was re-examined;
- the multinight ties were not rerun;
- the old outputs (`pre_veto_20261214` in each night's `relphot/lc`) and the two dumps are still on disk.
