# Night-constant pass-3 PSF fit half-size: full-night validation (T80S 20251220/22/24)

Date: 2026-10-13. Code: branch `psf-fwhm-fix`, commit `ac0986c` (worktree `/home/herpich/relphot-wt/psf-fwhm-fix`, only `scripts/psf/run_night.py`). Not merged, not deployed; no DB writes, nothing written under `/mnt/sto01`.

## Problem
Production pass 3 fits each frame with half-size `ceil(2.2*FWHM)` (`psfphot.py:343`), which steps 7/8/9 px with seeing. Each step changes the pixels, neighbours and sky entering the fit, so per-star PSF flux depends on FWHM; relphot's ensemble removes the common part, the star-specific part survives as false transits (night 47 = 20251224: 1099 transit candidates).

## Fix
One pass-3 half-size per night: `max(ceil(PSF_HS_K*median PSFEx FWHM), ceil(1.6*max FWHM))`, clamped 6..17, `PSF_HS_K` default 2.0, `PSF_HS_K=0` restores the per-frame default. Result: 7 px on all three test nights (10 px expected on 20251219, untested). A rerun needs only pass 3 + finalize; pass 1/2 products stay valid.

## Method
- Pass 3 + `finalize.py` rerun with the patched code, inputs (`pass1/`, `raw_ref/`, `static_extras.csv`, `pos_offsets.csv`, a copy of `psfex/`) from production.
- Relphot chain into scratch: `frames_for_relphot.py`, `ingest --photometry forced`, `reference --no-variables`, `lightcurves --no-variables`, `clip_lc.py 4.0 15`, `search --no-plot` (scratch search cache).
- Control "base": the same chain on the production PSF catalogues with today's code. Base is bit-identical to production (1099 / 182 / 28 candidates, same floors), so all differences are due to the PSF change.
- Units: one at a time, `MemoryMax=24G`, `MemorySwapMax=0`, `OMP_NUM_THREADS=1`, `CPUQuota=700%`, never started below 30 GB available. Pass 3 at 7 procs needs ~9 GB anon (~1.3 GB/proc); the 24G cap was reached by page cache only, no OOM.

## Acceptance
| Criterion | Result |
|---|---|
| PC1 variance fraction drops | Met on all three nights |
| PC1 correlation with FWHM drops | **Not met** (unchanged or slightly higher) |
| No CONFIRMED event lost | Met, trivially: no CONFIRMED transit exists on nights 45/46/47; the 4 CONFIRMED variables of night 45 are all as recovered as in prod (8992 gained) |
| Floor not worse than 5.7 mmag | Met: 5.5 / 5.5 / 4.9 mmag (prod 5.7 / 5.9 / 5.1) |

## Relphot-level metrics (frames kept in prod, base and fix)
DB nights 47/46/45 = 20251224/20251222/20251220. Production values do not reproduce the earlier quoted definitions (0.0185 mag/px, PC1 26 %, r 0.97); compare within a row.

| Metric | 47 prod | 47 fix | 46 prod | 46 fix | 45 prod | 45 fix |
|---|---|---|---|---|---|---|
| Frame-median mag vs FWHM slope (mag/px) | 0.0071 | 0.0053 | 0.0074 | 0.0056 | 0.0073 | 0.0063 |
| PC1 variance fraction | 18.1 % | 12.8 % | 23.7 % | 16.9 % | 12.4 % | 9.2 % |
| \|r\|(PC1, FWHM) | 0.983 | 0.978 | 0.992 | 0.995 | 0.939 | 0.958 |
| Scatter ratio p90 | 1.169 | 1.047 | 1.217 | 1.086 | 0.901 | 0.851 |
| Noise floor, relphot log (mmag) | 5.7 | 5.5 | 5.9 | 5.5 | 5.1 | 4.9 |
| Bright-star rms (mmag) | 9.66 | 9.28 | 9.91 | 9.16 | 8.41 | 8.25 |

Per-star rms ratio fix/prod (median, q10/q90, fraction < 1): 47: 0.964, 0.77/1.13, 62 %; 46: 0.929, 0.68/1.18, 65 %; 45: 0.985, 0.80/1.15, 57 %. Uniform with magnitude; ~10 % of stars get worse by >12-18 %.

Catalogue level: star-specific seeing-slope scatter (6-12k counts, null-subtracted) drops 31 % / 37 % / 37 %; global per-frame slope (real seeing, removed by relphot) unchanged.

## Transit candidates
| Night | Prod | Fix | SNR >= 8 prod -> fix | Kept / lost / new |
|---|---|---|---|---|
| 47 | 1099 | 888 (-19 %) | 259 -> 228 | 645 / 454 / 243 |
| 46 | 182 | 79 (-57 %) | 10 -> 3 | 28 / 154 / 51 |
| 45 | 28 | 26 | 0 -> 0 | 12 / 16 / 14 |

Lost and new candidates both sit at threshold (median SNR ~6.4), so the candidate set churns more than the net counts show. Of the 19 night-47 events left open after the bulk reject (since rejected by eye on 2026-10-13), 18 were in prod and 10 survive in fix.

Pile-up frames on night 47 (candidates per frame, prod -> fix): 15: 69->43, 17: 107->82, 25: 73->68, 28: 91->57, 45: 111->102, 61: 89->54; these six hold 49 % -> 46 % of all candidates. Not explained by FWHM or faint-ZP jumps (frame 45: dFWHM = 0; Spearman count vs |dFWHM| +0.08 / +0.11). A second mechanism, not the half-size, drives the pile-up.

## Side effects
- Night 47 fix run drops 2 extra frames (40, 56) at relphot's frame-quality cut: their scatter is unchanged, but the night median improved, raising their z-scores above the cut.

## Verdict
The fix removes about a third of the star-specific seeing dependence, lowers the floor 0.2-0.4 mmag and improves per-star rms 2-7 % (median), but it is not the main cause of the night-47 false transits: candidates drop only 19 % there, PC1 stays aligned with FWHM, and the frame pile-up persists. Open: the pile-up mechanism; whether to merge the fix for its noise gain.

Scratch outputs: `/ssdsto1/data/mnt/psf_fwhm_fix/val/` (scripts, logs, run products).
