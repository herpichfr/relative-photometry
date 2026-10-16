# Full rebuild: twilight-flat repair of all T80S nights, PSF refit of all nights, DB reload — 2026-10-13/15

Follow-up to `flat_twilight_night47_REPORT.md`. User decision of 2026-10-13: merge the robo43 flat fix,
repair every contaminated night, refit every night with the fixed-position pass 3 and the night-constant
pass-3 half-size (`psf-fwhm-fix`), drop all previous vetting, and reload the whole DB.

Scripts, lists, QC tables and logs: `tests/reports/flatfix_all/`.

## 1. Code state

| repo | change | commit |
|---|---|---|
| robo43 | `flat-twilight-scaling` merged into `main` (per-frame scaling, star masks, compact-peak QC); editable checkout switched to `main` | `1b9d21c` (local, not pushed) |
| relphot | `psf-fwhm-fix` merged (night-constant pass-3 half-size, `PSF_HS_K` 2.0) | `73154f0` (local, not pushed) |
| relphot | `psf_night.sh`: `PSF_NP` override | `ce57de4` |

Every night's `psf/PROVENANCE.txt` records git HEAD `73154f0` and has `psf_work/pos_offsets.csv` (pass 3).

## 2. New master flats

All T80S masters had been built by the old builder from twilight sky flats labelled `dome`. Four input
sets cover all T80S nights; the ROBO43 masters (0909 V sky, 0911 R dome) have 3 and 13 QC peaks and were
left as they were.

| set | nights | flats | QC compact peaks old → new |
|---|---|---|---|
| set13 | 20251104 – 20251218 | 13 | 9,460 → 499 |
| set22 | 20251219, 20251220 | 22 | 718 → 487 |
| set21 | 20251222 (same inputs as 20251224) | 21 | 19,228 → 495 |
| setG | 20250610, 20250629, 20250808 | 21 of 22 | 1,034 → 173 |

- Built with `robo43 reduce --instrument t80s --config t80s.toml` (`flat_min_level_frac` 0.15) on the raw
  sky flats and biases (`build_masters.sh`, `inputs_set*.txt`); coldpix maps only for sets of >= 20 flats.
- The new masters had 1–9 pixels <= 0 at a dead spot (x ≈ 804, y ≈ 7797). `sanitize_master.py` replaces
  them with the old master's value per night (card `FLATSANI`); `repair_flat.py` refuses non-positive flats.
- Ratio check (20250610): every pixel with new/old outside 0.5–2 has DQ & 191 set; the 0.1–99.9
  percentiles of the ratio are 0.994–1.024.

## 3. Frame repair (no re-reduction)

`repair_night.sh` per night (22 T80S nights, 1081 frames, ~30 s per frame, `repairs_all.sh`, done 12:32
on 2026-10-14): sanitize the master, `flatfix_night47/repair_flat.py` (SCI · old/new, ERR and WEIGHT
recomputed, cards `FLATFIX`/`FLATOLDS`/`FLATNEWS`), originals moved to
`/mnt/sto01/scratch/flatfix_old/T80S/reduced/<N>/orig_proc`, old master and coldpix kept as
`calib/superseded/*_pre_fix.fits`, new `master_flat_<F>_sky.fits` (and coldpix if built) copied into
`calib/`, `FLATFIX` checked on every frame.

- 20251104 – 20251218 needed `--force`: their frames' HISTORY `FLATFIL` sha differs from the disk master
  because of the 2026-10-06 READOUTM header-only patch. All other nights matched.
- 20251224 had been repaired before (night 47 → 48) and was only refit.
- Spot check 20251104: 45/45 frames carry `FLATFIX`; the installed master is byte-identical to the
  sanitized one.

## 4. DB wipe and reload

- Vetting archived before the wipe: `flatfix_all/vetting_detections_20261013.csv` (3855 rows),
  `vetting_night_reviews_20261013.csv` (3423), `vetting_objects_20261013.csv` (0).
- Backup pinned: `/ssdsto1/data/relphotDB/backups/pre_full_rebuild_20261013_2341.dump`.
- All 26 relphot tables truncated (`RESTART IDENTITY CASCADE`; `schema_version` kept), worker and web
  restarted 2026-10-13 23:51.
- `psf_all.sh` → `redo_night.sh` per night in date order (old `psf/` and `relphot/` moved to
  `/mnt/sto01/scratch/psf_prev_20261013/`, forced and aperture catalogues moved back, then
  `scripts/psf/psf_night.sh`, which loads the night). 25 nights, 2026-10-14 00:23 → 2026-10-15 00:54,
  ~1 h per T80S night.
- `run_full_rebuild_ties.sh`: `mn_0610_0629_full_psf` (mn_run 1, both nights core) and
  `mn_1104_1224_full_psf` (mn_run 2, anchor 20251105, core 1104–1107, loose 1112–1224: tie rows
  1,571,225, internight 31,493, ls_periodic 31,643, bls 5,196, recurrent 160), then
  `analyze --all --keep-vetted` (723 s) and a backup (`relphot_20261015_0146.dump`, 5.5 GB).
  REBUILD_ALL_DONE 2026-10-15 01:54.

## 5. Result per night

Per-night detections (`mn_run_id` NULL). "old" = the DB before the wipe (from the pinned dump);
"open" = transits without an auto verdict. Nothing is user-vetted yet.

| night_id | night | frames (kept) old → new | stars | transits old → new | open | variables old → new |
|---|---|---|---|---|---|---|
| 1 | T80S 20250610 | 59 (58 → 59) | 1,340 | 4 → 0 | 0 | 3 → 1 |
| 2 | T80S 20250629 | 59 (57 → 55) | 2,379 | 2 → 4 | 4 | 7 → 6 |
| 3 | T80S 20250808 | 41 (40 → 41) | 1,022 | 0 → 1 | 1 | 0 → 1 |
| 4 | ROBO43 20250909 | 572 (507 → 511) | 121 | 53 → 53 | 36 | 21 → 14 |
| 5 | ROBO43 20250911 | 351 (314 → 316) | 404 | 6 → 5 | 5 | 2 → 2 |
| 6 | T80S 20251104 | 45 (44 → 44) | 74,634 | 154 → 17 | 13 | 84 → 32 |
| 7 | T80S 20251105 | 73 (65 → 66) | 68,615 | 442 → 65 | 37 | 78 → 26 |
| 8 | T80S 20251106 | 69 (64 → 63) | 62,890 | 141 → 16 | 12 | 33 → 9 |
| 9 | T80S 20251107 | 67 (64 → 65) | 158,601 | 241 → 59 | 24 | 220 → 140 |
| 10 | T80S 20251112 | 27 (23 → 23) | 140,863 | 72 → 58 | 52 | 58 → 20 |
| 11 | T80S 20251118 | 27 (23 → 23) | 133,877 | 27 → 28 | 28 | 275 → 86 |
| 12 | T80S 20251130 | 27 (27 → 27) | 117,005 | 162 → 29 | 24 | 67 → 10 |
| 13 | T80S 20251201 | 41 (37 → 37) | 97,268 | 41 → 11 | 7 | 47 → 38 |
| 14 | T80S 20251204 | 40 (40 → 40) | 71,220 | 75 → 15 | 15 | 55 → 24 |
| 15 | T80S 20251206 | 42 (41 → 38) | 98,591 | 49 → 32 | 15 | 88 → 54 |
| 16 | T80S 20251207 | 67 (67 → 65) | 166,735 | 391 → 41 | 15 | 318 → 124 |
| 17 | T80S 20251208 | 42 (36 → 36) | 119,671 | 39 → 36 | 32 | 120 → 66 |
| 18 | T80S 20251209 | 67 (66 → 63) | 117,203 | 431 → 36 | 26 | 135 → 61 |
| 19 | T80S 20251210 | 69 (68 → 69) | 134,688 | 366 → 32 | 26 | 194 → 60 |
| 20 | T80S 20251211 | 67 (66 → 63) | 138,561 | 454 → 56 | 25 | 142 → 120 |
| 21 | T80S 20251218 | 37 (36 → 36) | 152,003 | 99 → 21 | 20 | 59 → 38 |
| 22 | T80S 20251219 | 42 (36 → 40) | 120,166 | 21 → 18 | 15 | 23 → 37 |
| 23 | T80S 20251220 | 27 (26 → 26) | 173,461 | 28 → 34 | 30 | 308 → 378 |
| 24 | T80S 20251222 | 39 (39 → 39) | 187,859 | 182 → 59 | 19 | 140 → 127 |
| 25 | T80S 20251224 | 80 (80 → 78) | 204,837 | 179 → 159 | 64 | 229 → 223 |
| | **total** | | | **3,659 → 885** | **545** | |

- Frame counts are unchanged on every night; kept frames move by a few either way.
- The transit count falls 4×, almost all of it on the set13 nights (1104–1218), which had both the
  star-contaminated master and no pass 3 (e.g. 20251105 442 → 65, 20251209 431 → 36, 20251211 454 → 56).
- 20251224 (already flat-repaired, already pass 3) moves only from the half-size change: 179 → 159
  transits, 86 → 64 open.
- Auto verdicts: 340 of 885 transits auto-rejected, 545 open. All 71,157 detections are UNCONFIRMED.

## 6. Kept for sign-off / cleanup

| path | size | content |
|---|---|---|
| `/mnt/sto01/scratch/flatfix_old/T80S/reduced/<N>/orig_proc` | 1.4 TB | unrepaired frames of the 22 nights |
| `/mnt/sto01/scratch/psf_prev_20261013/` | 71 GB | previous `psf/` and `relphot/` of all 25 nights |
| `calib/superseded/*_pre_fix.fits` in each T80S night | small | old masters and coldpix |
| `pre_full_rebuild_20261013_2341.dump` | 6.5 GB | DB before the wipe, vetting included |

The scratch `/ssdsto1/data/mnt/flatfix_all` (built masters, sanitized copies, logs) was removed after this
report; scripts, lists, QC tables and logs are in `flatfix_all/`.

## 7. Open items

- Push robo43 `main` and relphot `main` (both local only).
- Delete `flatfix_old` and `psf_prev_20261013` after sign-off.
- Optional robo43 follow-up: a DQ flag for filled flat pixels.
