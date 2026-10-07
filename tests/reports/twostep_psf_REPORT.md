# "Two-step phot" on PSF photometry vs seeing (2026-10-05)

Read-only analysis (RESEARCHER; spot-checked by the main session). No code, DB or production-file changes.

## Question

While vetting the PSF DB, the user marked 20 star-nights "Two-step phot" (light curve jumping between two flux levels;
`relphot.user_night_review.note`, all EXOP REJECTED): 10 on 20251130 and one or two on 1105, 1106, 1107 (2), 1201, 1204, 1206,
1207, 1209 and 1210. Does the two-level behaviour correlate with seeing?

## Verdict

**Yes, strongly, but through a seeing-dependent switch in the PSF fit, not through blending in the extraction.** In 19 of the 20
the high level is exactly the set of frames where the centroid refinement `sf.refine` (`scripts/psf/psfphot.py` ~l.435) ran
(DX/DY_REFINE != 0), with 100 % concordance. The catalogue (master) position of these stars is off by a stable ~1.1 px (sd 0.02-0.09
px per star). When the refinement does not run, the flux is fitted at the wrong position and comes out 7-31 % low.

Spot check (main session, PSF catalogues of 20251130, obj 40618): frames 0-10 refined (DX ~ +1.0 px), median flux 48.9k;
frames 11-25 unrefined (DX = 0), 42.5k (-13 %); the last frame refined again, 49.2k.

## Which gate toggles

All three refine gates depend on the PSFEx model FWHM of the frame:

| gate | stars | mechanism | replay evidence |
|---|---|---|---|
| K > 6 | 6 | stamp half-size `hs = ceil(2.2*psf_fwhm)`; a broader PSF brings more sources into the stamp; refine requires K0 <= 6 (`KREF`) | `KREF=99` restores refinement, +10-13 % flux |
| ISO | 7 | nearest static-extra / master source at 2.9-3.5 px; refine requires distance > 0.8*psf_fwhm (pass 2), so it switches off at FWHM 3.6-4.2 px | threshold reproduced |
| cap | 5 | true offset 1.20-1.32 px straddles `MAXSHIFT_REF = 1.2` px; above the cap the position reverts | `MAXSHIFT_REF=3` gives +11-40 % in the unrefined frames |

Two stars have no clear gate. 46988 (1204) never toggles refine and has a 4.2 % dip in frames 31-39: a real dip or PSF mismatch,
unresolved. 44744 (1105) is assigned "cap" by inference only, not replayed. Switches (b) peeled companions (NPEEL = 0 in every frame)
and (c) the faint-star zero point (FZP_MAG = 0; all stars have SNR > 30) are ruled out. The replay reproduces the catalogues exactly
on 1130, 1107, 1207 and 1210, but not on 1105, whose raw fits predate the shift-field commit da4b356. 1105, 1106, 1201 and 1204 are
refinalize runs. The gate is inferred, not replayed, for 1105, 1106, 1206 and 1209.

## Per star (seeing = PSFEx FWHM; AUC = P(FWHM higher in the high level))

| date | obj | mag | rho | step % | AUC | gate |
|---|---|---|---|---|---|---|
| 1105 | 44744 | -12.04 | -0.31 | 12 | 0.11 | cap? |
| 1106 | 46736 | -12.27 | -0.72 | 19 | 0.00 | ISO? |
| 1107 | 15828 | -11.91 | -0.34 | 26 | 0.22 | cap |
| 1107 | 51619 | -11.78 | +0.57 | 23 | 0.32 | cap |
| 1130 | 40618 | -11.60 | -0.79 | 14 | 0.00 | K |
| 1130 | 42234 | -11.86 | -0.55 | 14 | 0.00 | ISO |
| 1130 | 42659 | -12.38 | -0.54 | 9 | 0.00 | ISO |
| 1130 | 44969 | -11.98 | -0.46 | 12 | 0.00 | ISO |
| 1130 | 47056 | -10.73 | -0.65 | 14 | 0.00 | K |
| 1130 | 47667 | -11.57 | -0.61 | 7 | 0.00 | K |
| 1130 | 47849 | -10.50 | -0.23 | 21 | 0.06 | ISO |
| 1130 | 48933 | -9.91 | -0.86 | 24 | 0.00 | ISO |
| 1130 | 52076 | -11.35 | -0.68 | 26 | 0.00 | K |
| 1130 | 53648 | -10.41 | -0.58 | 13 | 0.00 | K |
| 1201 | 47993 | -11.68 | -0.74 | 10 | 0.00 | K |
| 1204 | 46988 | -13.22 | +0.48 | 4 | 0.87 | none |
| 1206 | 28256 | -11.59 | -0.74 | 15 | 0.00 | ISO? |
| 1207 | 38248 | -11.17 | +0.87 | 31 | 0.93 | cap |
| 1209 | 42295 | -10.59 | -0.67 | 29 | 0.03 | ISO? |
| 1210 | 2185 | -11.80 | -0.55 | 12 | 0.02 | cap |

"?" = gate inferred, not replayed. 15/20 have |rho| > 0.5; 17/20 are negative (flux drops as the PSF broadens, i.e. refine switches
off). The positive cases are "cap" stars, for which a broader PSF happens to keep the fitted shift under 1.2 px.

## Controls (|rho| vs PSFEx FWHM; same nights, unreviewed stars)

| set | n | median | fraction > 0.5 |
|---|---|---|---|
| flagged | 20 | 0.60 | 75 % |
| control A (mag + crowding matched) | 399 | 0.36 | 36 % |
| control B (also chi2r matched) | 367 | 0.81 | 73 % |
| reviewed "Noise" / "Systematics. Noise" | 73 | 0.27 | 18 % |

The flagged stars exceed control A (Mann-Whitney p = 0.001) and the noise set (p < 1e-4), but not the chi2r-matched control B:
**62 of 367 unflagged high-chi2 stars show the same refine offset (> 8 %, d' > 5)** (control A 3, noise set 11). The effect is
therefore not limited to the 20 the user found. Bright stars with a high fit chi2 are the population at risk.

## Night 20251130 (10 flagged)

The level state is shared: pairwise level agreement 0.94, against 0.62 for random control-A pairs. All 10 are high in frames
0-10 and low in frames 11-25. There the PSFEx FWHM crosses ~4.1 px, `hs` goes from 9 to 10 and K goes from 6 to 7. FWHM stays at
4.1-4.4 px afterwards. Each star is coupled to the seeing stepwise, through its own gate threshold.

## Corrections to assumptions

- DB `frame.fwhm` is not the seeing. It is the median over all catalogue sources (`ingest.py`), and it is anticorrelated with the
  PSFEx FWHM on 13 of 14 nights (rho -0.93 to -0.14; +0.53 on 1204). Against it, the flagged median rho is only +0.19, which hides
  the effect. Use the PSFEx FWHM for seeing.
- 19 of 20 flagged stars have no master source within 6". The neighbours that matter are pass-2 static extras 1.6-2.7" away, so
  Gaia / master crowding counts do not identify them.
- PSF catalogue rows are per frame, keyed by the master `NUMBER`. The mapping used is DB object -> `starstats` RA/Dec (exact match) ->
  `NUMBER`.

## Not checked

- Why the master positions are ~1.1 px off: proper motion vs the master epoch, or a blend-biased median detection centroid (likely
  given the close static extras). Gaia proper motions were not available offline.
- Detector position of the flagged stars.
- Comparison-star flips (ruled out only indirectly: the step is in the catalogue flux of the target itself, rho 0.89-1.00).
- The replay for 1105, 1106, 1206 and 1209.

## Options (option 2 implemented, see the next section)

1. Refine always for stars above the SNR gate, dropping the K and ISO gates or making them FWHM-independent, and raise or remove
   the 1.2 px cap for stars with a stable per-star offset.
2. Use the per-star median refined offset (across the night) as a fixed position correction in every frame. This keeps the
   positions fixed, so no per-frame state switch.
3. Fix the master positions upstream (Gaia positions with proper motion, or a deblended centroid).
4. An interim flag: refine state toggling within a night, with a flux step between refined and unrefined frames (catches the 62
   control-B stars too).

## Implementation of option 2 (2026-10-05, new nights only)

Chosen by the user: option 2, for nights processed from now on (T80S 20251211 onwards); the nights already loaded (T80S up to
20251210, ROBO43 20250911) are not redone. `scripts/psf/run_night.py` now runs three passes:

- pass 2 (unchanged fit, per-frame refinement) -> `psf_work/raw_ref/`;
- `psf_work/pos_offsets.csv`: per master star (`NUMBER`) the median sky offset (xi, eta in arcsec) of its refined positions over
  the frames where it was refined, for stars refined in at least `OFF_NMIN` = 3 frames;
- pass 3 -> `psf_work/raw/` (read by `finalize.py`): every frame again with refinement off (`fit_frame(..., xy_off=, refine=False)`),
  each star at its catalogue position plus its fixed offset through the frame WCS. `DX_REFINE` / `DY_REFINE` hold the applied offset.

Test on 20251130 (27 frames, scratch run with the production PSFEx models and static extras; old = production `raw/`, new = pass 3;
frame-normalised magnitudes, robust rms = 1.4826 MAD):

- Pass 2 reproduces production exactly (flux, flags, dx identical).
- 97163 stars got an offset: median 0.30 px, 95 % 1.02 px, 27453 above 0.5 px.
- The 10 flagged stars: refined-minus-unrefined level 0.10-0.27 mag -> |0.002-0.050| mag (8 of 10 below 0.018); robust rms 0.020-0.129
  -> 0.007-0.032 mag.

| obj | step old [mag] | step new [mag] | rms old | rms new | offset [px] |
|---|---|---|---|---|---|
| 40618 | -0.138 | +0.002 | 0.092 | 0.010 | 1.03 |
| 42234 | -0.145 | -0.003 | 0.049 | 0.007 | 0.79 |
| 42659 | -0.104 | +0.006 | 0.020 | 0.008 | 0.66 |
| 44969 | -0.131 | -0.005 | 0.043 | 0.007 | 1.00 |
| 47056 | -0.154 | -0.050 | 0.059 | 0.030 | 1.11 |
| 47667 | -0.097 | -0.007 | 0.080 | 0.011 | 1.00 |
| 47849 | -0.211 | +0.018 | 0.072 | 0.032 | 1.10 |
| 48933 | -0.243 | -0.008 | 0.129 | 0.024 | 1.05 |
| 52076 | -0.266 | +0.017 | 0.054 | 0.018 | 1.15 |
| 53648 | -0.139 | -0.023 | 0.099 | 0.021 | 1.10 |

- All 24901 "switching" stars (refined in 2-25 of 27 frames, good in all): median |step| 0.076 -> 0.035 mag, |step| > 0.05 mag
  15969 -> 9534, median robust rms 0.051 -> 0.043 mag. The remaining step is mostly noise of faint stars (the step is measured
  between frame groups chosen by the old refine state).
- All stars good in every frame, median robust rms by night-median SNR (old -> new; fraction worse / better by > 20 %):

| SNR | n | rms old | rms new | worse | better |
|---|---|---|---|---|---|
| 5-10 | 2645 | 0.1851 | 0.1743 | 0.085 | 0.226 |
| 10-20 | 13138 | 0.0973 | 0.0897 | 0.074 | 0.251 |
| 20-50 | 75716 | 0.0447 | 0.0429 | 0.078 | 0.174 |
| 50-100 | 24304 | 0.0217 | 0.0203 | 0.079 | 0.240 |
| 100-300 | 14715 | 0.0103 | 0.0097 | 0.088 | 0.247 |
| > 300 | 861 | 0.0046 | 0.0045 | 0.108 | 0.193 |

- Cost: pass 3 took 198 s for 27 frames (13 workers), against 567 s for pass 2 (the refinement is the expensive part).
- Not checked: the full relphot chain on the test night (the first production night with pass 3 is 20251211); nights with
  meridian flips (offsets are applied in sky coordinates, so a flip is handled, but none was tested).

## Files

`tests/reports/figures/twostep_psf/`: `twostep_seeing.png` (example light curves coloured by PSFEx FWHM; flux vs FWHM by refine
state; |rho| flagged vs controls; the 1130 level map), `flagged_table.csv`, `gates.csv`, `per_star_stats3.csv`, `replay2_table.csv`.
Option-2 test: `fixedpos_compare.py` (old vs new raw fits), `fixedpos_1130_compare.txt` (its output), `fixedpos_1130_run_fit.log`.
Scratch scripts (`extract.py`, `analyze*.py`, `gates.py`, `replay*.py`, `fig.py`) were in `/ssdsto1/data/mnt/twostep_psf/`, deleted
after this report. The 20251130 test run (/ssdsto1/data/mnt/fixedpos_test) was deleted after the implementation section was written.
