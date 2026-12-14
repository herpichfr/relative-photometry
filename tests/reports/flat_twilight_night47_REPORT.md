# Twilight master-flat fix and T80S 20251224 (night 47) reprocessing — 2026-10-13

Follow-up to `transit_pileup_REPORT.md`: the night-47 false-transit pile-up was traced to ~19k
compact star residuals in the night's master flat (21 twilight sky flats from 5 nights, combined
unscaled and mislabelled `R:dome`, so sigma clipping never rejected stars). This report covers the
robo43 fix, the in-place repair of the night's reduced frames, the drop and reingest of the night in
the relphot DB, and the multinight re-tie.

## 1. robo43 fix (branch `flat-twilight-scaling`, NOT merged)

Worktree `/home/herpich/robo43-wt/flat-twilight-scaling`, on top of main `0428644`:

| commit | content |
|---|---|
| `5d0a893` | twilight classification (raw IMAGETYP / OBJECT / file name), per-frame level scaling before clipping, per-frame star masks, compact-peak QC (`FLATQC*` cards); key `R:sky`, file `master_flat_R_sky.fits`; dome masters bit-identical |
| `f26edf9` | review fixes: two-pass star mask (pass 2 detects stars against frame / preliminary master, so static structure divides out; persistence fallback removed — it re-admitted stars repeating within a few px), token-based classification with IMAGETYP > OBJECT > file name priority, header re-read of IMAGETYP for old inventories, mixed-group warning, warning when a reused master predates `FLATKIND`, `nanmedian` levels and drop of frames with a non-finite level, zero weight where only one frame survives |
| `4887ba4` | real-data fixes: column/row streaks (>= 69 px runs of masked pixels) are static structure, not stars; pass-1 static pixels exempt from pass-2 masking; QC warning threshold 20 peaks/Mpx |

Test suite: 768 passed (731 before the branch).

### Real-data trials (21 sky flats of 20251224, systemd units, 32 GB cap)

| master | code | QC peaks (per Mpx) | max ratio | filled px (star in every frame) | coldpix | wall / peak mem |
|---|---|---|---|---|---|---|
| production pre-fix `master_flat_R_dome.fits` (`d74bc90a…`) | old | 19,230 (226) | 1.45 | — | — | — |
| v1 `99de7eec…` (used for the repair) | `5d0a893` | 498 (5.9) | 1.45 | — | 63,523 | ~200 s |
| v2 | `f26edf9` | 554 (6.5) | 1.13 | 111,446 | 48,190 | 561 s / 19.3 GB |
| v3 `8aca8b42…` (branch head) | `4887ba4` | 495 (5.8) | — | 7,621 | 65,810 | 406 s / 13.6 GB |

- The ~500 peaks left in every clean master are mostly fixed detector structure. Two independent
  halves of the flat set (A/B) share 71 % of their peaks within 4 px.
- **v2 defect.** The varying-pixel test misread additive bright-column segments as stars, because
  their relative excess changes with the sky level. That filled 9 px-wide streaks, 100–250 px long,
  with a smooth value. `4887ba4` fixes it.
- **v3 vs v1.**
  - Outside the filled pixels the two masters agree to a MAD of 7e-5 (v2 and v1 differ by the same amount).
  - About 2,600 extra cold pixels appear, almost all in the first and last row bands, with values near the 0.8 threshold.
  - The 7.6k remaining filled pixels are short (< 69 px) segments of bad columns.
  - The master flat has no DQ plane and reduction does not read its WEIGHT. These pixels therefore get a smooth flat value: no pixel-response correction at about 0.009 % of the detector, all on defective columns.
- Night 47 was repaired with v1. v3 differs only at bad-column segments and edge pixels, so the night was not repaired again.

### Not deployed

- robo43 is installed editable from `/home/herpich/Dropbox/robo43-reduction-pipeline`. That checkout is on `seestar-astrometry-report`, not on `main`.
- The fix reaches production only once it is merged and the checkout is switched. This needs the user's go-ahead.
- Existing nights keep their pre-fix masters. With `4887ba4`, `reduce.py` only warns when it reuses a master that has no `FLATKIND`.

## 2. Repair of the reduced frames (no re-reduction)

`repair_flat.py` (kept in `flatfix_night47/`), with `r = old_flat / new_flat` (v1 master):

- `SCI_new = SCI_old · r`.
- `ERR = sqrt(RN_map² + max(SCI, 0))`, recomputed as in robo43 `reduce/frame.py`.
- `WEIGHT = build_weight(ERR, DQ)`. DQ is unchanged.

The guards are listed below. All 81 `TOO-*_proc.fits` were repaired and verified.

- The script refuses frames that already carry `FLATFIX`.
- The old-flat sha must match the sha in the frame's HISTORY `FLATFIL`.
- The ERR is cross-checked against the original ERR.
- Partial outputs are removed on error.
- It writes the cards `FLATFIX`, `FLATOLDS` and `FLATNEWS` (`99de7eec…`).
- The new `calib/master_flat_R_sky.fits` and `coldpix_R_sky.fits` replace the old ones, which are in `calib/superseded/*_pre_fix.fits`.
- The unmodified frames and the old `psf/` and `relphot/` are kept in `/mnt/sto01/scratch/flatfix_old/T80S/reduced/20251224/` (116 GB) until sign-off.

The old aperture and forced catalogues were kept, because they supply only positions and seeds.
The PSF fit, relphot and DB load were rerun with `scripts/psf/psf_night.sh`. That run took 2 h 13 min: FIT 6135 s, RELPHOT 871 s.

## 3. DB drop and reingest

- **Backup.** `/ssdsto1/data/relphotDB/backups/pre_night47_drop_20261013_1718.dump` (7.1 GB).
- **Drop.** `drop_night.py 47 T80S 20251224 --apply` (kept in `flatfix_night47/`) removed the night and everything that cascades from it:
  - 80 frames, 205,733 star_night rows, 1,298 detections and 492 user reviews (all of night 47's vetting, by request);
  - 87,113 tie rows, 4,980 period estimates and 31,183 night periodograms;
  - 13,234 stale combined periodograms and 11,925 orphan objects.
  - The vetted counts of other nights were unchanged, which the script checks. The drop took 36 s.
- **Reingest.** night_id **48**, frames 80/80, stars 205,587. Detections: transit 179, variable 229. 0 reviews.
- **Loose re-tie.** `mn_1104_1224r_loose_psf` (mn_run 11) replaced `mn_1104_1224_loose_psf` (mn_run 10, which had no vetted detections):
  - load-multinight: internight 34,567, ls_periodic 35,425, bls 8,605, recurrent 217;
  - then `analyze --all --keep-vetted` (873 s).
- **Vetted detections of all other nights** are identical before and after: `vetted_other_nights_{before,after_tie}.csv`.

## 4. Result for night 20251224

| | old (night 47) | new (night 48) |
|---|---|---|
| transit detections | 1099 | 179 |
| auto-rejected | 695 | 93 (similar events 62, PSF systematic 24, no baseline 3, variability 3, no dip 1) |
| left open after auto verdicts | 404 | 86 |
| survivors after the user's bulk reject | 24 | — |

Transit mid-times in ten equal bins across the night:

```
old all   [28, 186, 170, 183, 20, 153, 79, 181, 86, 13]
new all   [ 8,  22,  40,   9,  7,   8, 30,  40,  6,  9]
new open  [ 7,   5,  10,   4,  5,   7, 20,  23,  2,  3]
```

- The time-correlated pile-up is gone. Each bin is 4–20× lower, and the clumps that remain are handled by the coincidence rule.
- None of the 24 old survivors (S/N 6.0–8.1) is detected again. They were flat artefacts too.
- 49 of the 86 open new transits are on objects that had a transit among the old 1099.

## 5. Open items

- **Merge and deploy robo43 `flat-twilight-scaling`.** This needs the user's go-ahead (see §1).
- **Other contaminated nights.** All T80S nights 20251104–20251222 except 20251219 and 20251220 have masters of the same kind. The 20251222 master has 19,228 QC peaks. They have not been repaired; this needs the user's decision.
- **Sign-off on night 48.** Delete `/mnt/sto01/scratch/flatfix_old/T80S/reduced/20251224` (116 GB) after the user signs off on night 48.
- **Possible robo43 follow-up.** Write a DQ flag for filled flat pixels.
