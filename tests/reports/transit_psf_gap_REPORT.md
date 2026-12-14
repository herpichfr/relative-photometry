# 109 open transits on T80S 20251222, and the PSF-systematic / data-gap auto-rejects (2026-10-09)

Investigation (read-only), a bulk review and a code change: branch `transit-psf-guard` (commits `8796c88`, `e72e0c6`), merged into main
by the user as `af3d3f1` (not pushed).

The production DB changed in two ways:
- the bulk reject of 80 events, through the web API;
- `relphot db analyze --all --keep-vetted` after the deploy.

## Question

T80S 20251222 (MC0087, R, 39 x 90 s, 2025-12-23 04:19-06:02 UT, `night_id` 46) produced 182 transit detections. 20251219 had 21 and
20251220 had 28. `analyze` auto-rejected 73: 68 coincidence, 3 no baseline, 1 no dip. **109 stayed open.** Are any real, why do they
exist, and why did the auto-rejects miss them?

## Verdict

**None of the 109 is a plausible transit.** They are systematics and noise, driven by the widest PSF-width excursion of the PSF-era
nights, by blends, and by dips placed at the night edges or inside a 20 min data gap.

The night's flats differ from 1219/1220: 13 Oct/Nov flats + 8 sky flats from 20251224, against 1217 + 1219. The evidence points to the
PSF, not to the flats; the flats were not tested by reprocessing.

## Evidence

- **PSF excursion.** The per-frame `psf_fwhm` (`psf/psf_faint_zp.csv`) runs:
  - 3.6 px in frames 0-9;
  - 3.8-4.13 px in frames 10-18 (worst frame 15, 05:10:48 UT);
  - 2.7-3.0 px from frame 22.
- **Faint-ZP scatter.** The faint-ZP `a_std` is 0.32. Other nights: 1219 0.20, 1220 0.16, 1218 0.18, 1211 0.26.
- **Common mode.**
  - PC1 of 108k normalised light curves (mag -12 to -9) holds 18 % of the variance and correlates -0.99 with `psf_fwhm`.
  - Sky is collinear with it (r 0.93), so the two cannot be separated; `psf_fwhm` is the quantity that enters the PSF model.
  - Blended stars carry 2x the PC1 amplitude.
- **Response per star, not per position.**
  - The spatial mean explains less than 1 % of the variance.
  - Only 5 of the 109 lie within 300 px of the border.
- **Transit-like rate.** Stars with transit SNR > 6:
  - 1222: 1.07e-3;
  - 1219: 1.8e-4;
  - 1220: 1.5e-4;
  - 1218: 6.2e-4;
  - 1211: 3.0e-3.
- **Error under-correction.** `frame_error_scale` peaks at only 1.29, while the star-to-star scatter at fixed magnitude is 1.9x the
  reference frame in frames 10-18.
- **Catalogue FWHM is the wrong regressor.** It is ANTI-correlated per frame with `psf_fwhm`: -0.78 on 1222, -0.86 on 1219. The R90
  seeing regressor of the transit search uses the catalogue FWHM, so it cannot see this effect.
- **Significance after detrending.**
  - With PC1-3 removed and errors rescaled by sqrt(chi2_red), the dip SNR has a median of 4.0; 99/109 are below 5 and none reaches 6.
  - Injecting dips with the same depth, T14 and tc into matched stars (545 trials) recovers 82 % at SNR >= 5 (median 8).
  - The false-alarm rate at SNR >= 5 is 0.2 %.
- **Data gap.** No frames between frame 11 (~04:43 UT) and frame 12 (~05:04 UT):
  - 24 of the 182 events have tc inside the gap;
  - 15 have ingress in the gap;
  - 3 have egress in the gap.

Primary cause of each of the 109, each counted once:

| cause | n |
|---|---|
| light curve follows `psf_fwhm` (\|r\| >= 0.8, or < 30 % of delta chi2 left after regressing it) | 35 |
| night edge, < 3 baseline epochs on one side | 49 |
| blended, red noise, SNR < 5 after detrending | 20 |
| marginal noise | 3 |
| SNR >= 5 after detrending | 2 |

The two SNR >= 5 events are det 559283 (obj 28596) and det 559483 (obj 69978). Both start at frame 15 and follow the PSF trend; the user
rejected both. Det 559281 (obj 27970) is similar.

## Why the existing auto-rejects missed them

- **Coincidence.** With 144 converged events on the night, the chance probability stays high: minimum p 1.7e-3 against max_p 1e-3. The
  rule also never counts unconverged shapes (38 of the 109).
- **No baseline.** It needs depth > 0.2; none of the 109 is that deep.
- **R90.** It is informational only, and regresses on the catalogue FWHM.

## Actions

1. **Bulk reject.**
   - The user rejected 29 by hand on the web, including 559283 and 559483.
   - The remaining 80 were set REJECTED with the note "Systematics. Noise" through `POST /api/detections/review`, one event per call, so
     night verdicts and object flags refreshed as in the UI. Their ids are in `transits_1222_bulk_reject_ids.txt`.
   - Night 46 has no open transits.
2. **`coincidence_max_p` 1e-3 -> 5e-2** (`[db]`; shape-based, min_similar 3 unchanged).
3. **New auto-reason `PSF systematic`** (`src/relphot/db/lc_rules.py`). It fires when the light curve follows the per-frame
   `psf_fwhm`.
   - Criteria: |r| >= `auto_psf_corr_min` (0.8), or less than `auto_psf_retained_max` (0.1) of the dip's delta chi2 is retained after
     regressing `psf_fwhm` plus a constant, with the dip as a box at the search window.
   - Settings: `auto_psf_enabled`, `auto_psf_min_epochs` (10).
   - A night without `psf/psf_faint_zp.csv` is not judged.
   - `auto_psf_retained_max` was 0.3 in the proposal. The user chose 0.1, because 0.3 newly hit 2 CONFIRMED events (det 90938, 94410).
4. **New auto-reason `dip in data gap`.**
   - A gap is a pause between kept frames longer than `auto_gap_cadences` (3) median cadences and `auto_gap_min_minutes` (15).
   - It fires when the search window overlaps a gap with fewer than `auto_gap_min_side_epochs` (1) window epochs on one side of it, so
     that ingress or egress is not observed.
   - A dip sampled on both sides of a gap is kept.
   - Setting: `auto_gap_enabled`.
   - The 15 min minimum avoids CONFIRMED hits: 2 at 0 min, 1 at 10 min, 0 at 15 min.

Both new rules use the detection's own tc and `duration_h`, so unconverged shapes are judged too. They write only
`auto_status`/`auto_reason` and never touch vetted events. No schema change. Tests: 952 passed.

## Validation (offline, production data, 3472 search transits on 23 nights, before the merge)

At the proposed `auto_psf_retained_max` 0.3:
- night 46: +60 auto-rejected (PSF 42, gap 17, coincidence +12), 133/182 in total;
- all nights: 813 newly auto-rejected (809 human-REJECTED, 2 UNCONFIRMED, 2 CONFIRMED).

At the adopted 0.1:
- the PSF rule fires 320 times (night 46: 97);
- 0 CONFIRMED are hit.

The gap rule at the 15 min default fires on night 46 (18) and night 3 (25 min gap, 181 fires).

## Production run (unit `analyze-transit-psf-guard`, 2026-10-09)

- Steps: backup, then `deploy/install.sh web` + `worker` (both active), then `analyze --all --keep-vetted` (747 s).
- The summary line judged 267 unvetted events: 248 auto-rejected (coincidence 219, PSF systematic 69, data gap 29, no baseline 16,
  no dip 13, edge outlier 2, variability 1).
- Diff against a snapshot taken before the run:
  - 1 event newly auto-rejected (night 40, PSF systematic, UNCONFIRMED);
  - 0 un-rejected;
  - open UNCONFIRMED transits 40 -> 39.
- Almost all events the validation would hit are already human-vetted, which `--keep-vetted` skips.
- CONFIRMED with an auto-reject are still only det 96990 and 96357, both from the old coincidence rule.
- The rules take effect on new nights.

## Not done / open

- **Search-side gap fix.** The transit search should not place box edges inside a gap.
- **R90 seeing regressor.** It still uses the catalogue FWHM; `psf_fwhm` is the better regressor.
- **Flats.** Not tested as a cause.

## Files

- `transits_1222_open109.csv`: the per-detection table, 50 columns incl. `primary_cause`.
- `figures/transits_1222/fig_frames.png`: per-frame `psf_fwhm`, faint ZP, delta chi2 shares and box coverage.
- `figures/transits_1222/fig_candidates.png`: 8 light curves with the PC1-3 fit and the `psf_fwhm` curve.
- `transits_1222_bulk_reject_ids.txt`: the 80 bulk-rejected det_ids.
- Scratch (pickles, PCA arrays, injection results, validation tables) in `/ssdsto1/data/mnt/transits_1222/` was deleted after this
  report.
