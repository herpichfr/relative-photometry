# Night 47 (T80S 20251224) transit-candidate pile-up: diagnosis

Date: 2026-10-13. Diagnosis only: no code change, no DB writes, nothing written under `/mnt/sto01`. Scratch (scripts, logs): `/ssdsto1/data/mnt/pileup47/`.

## Question
Production relphot gives 1099 transit candidates on 20251224; frames 15, 17, 25, 28, 45, 61 hold 49 % of them. A night-constant pass-3 PSF fit half-size (branch `psf-fwhm-fix`, `tests/reports/psf_fwhm_fix_REPORT.md` there) left the pile-up almost unchanged, so the cause had to be something else.

## Verdict
- Mechanism: small-scale structure in the master dome flat (`calib/master_flat_R_dome.fits`, ~45,000 compact bright blobs, relative flat 1.05-1.2, ~6x5 px, uniform over the detector, not in the DQ or cold-pixel masks) combined with a pointing jump. Across the 656 s gap between frames 38 and 39 the field re-centres by dy +6.3 px, dx -2.4 px, so every star lands on a different flat footprint and its PSF flux steps by a star-specific amount of random sign. Flux falls where the flat is high (slope k = -1.2 to -2.7, i.e. at least as fast as 1/flat).
- The "pile-up frames" are not bad frames: they are where the search's fixed tc grid (0.1 h, 41 distinct tc values) and 15-value duration grid put a box with one edge at the gap.
- Not a PSF/FWHM problem: seeing, faint-star zero point, sky, transparency, airmass, focus and temperature series do no better than random control series.
- The root cause is in reduction/flat-fielding (robo43; not inspected). It can be mitigated in `psfphot.py` (PSF rerun) or in `transit_search.py` (no rerun).

## Hypotheses
| # | Hypothesis | Result | Evidence |
|---|---|---|---|
| 1 | Single/few-frame dips | Rejected | median 23 in-transit frames (min 8); median top-frame share 0.17; per-frame residual scatter flat (0.85-1.09) |
| 2 | Detector-scale spatial clustering | Rejected | 5x5-grid rate 2.4-7.1 per 1000 stars, no hot region; blend fraction 39 % in candidates and in all stars; structure is pixel-scale |
| 3 | Magnitude dependence | Weak | rate 1.3-1.5 % at mag < -12, 0.1-0.4 % at mag > -9 (lower noise of bright stars); the flat effect is fractional |
| 4 | Other per-frame quantities | Rejected | 5 global series (FWHM, faint ZP, sky, transparency, airmass) leave 459; 5 random-walk series 533, 5 block-permuted FWHM 490 |
| 5 | Gap / frame ordering | Supported, dominant | 707 candidates (64 %) have a box edge within +-1 frame of the gap, 766 (70 %) incl. boxes straddling it |
| 6 | Same on night 46 | Different | see below |

## Gap evidence
- Frame 17 = the 1.6 h box ending at the gap (92 of its 107); frame 45 = the 0.55 h box starting at it (78 of 111); frame 28 = the 0.7 h box ending at it (60 of 91); frames 15 and 61 likewise (1.75 h, 1.6 h).
- The six pile frames hold 49 % of all candidates but 29 % of those not involving the gap.
- A step regressor at frame 39 leaves 343 candidates (31 %); steps elsewhere leave 45-88 %.
- The offline reproduction of `search_one_star` reproduces production exactly (1099 candidates, SNR/tc/duration to 1e-6).

## Flat evidence
- Per-star circular time shifts of the residuals leave 124 candidates: ~90 % need a time-locked common structure.
- The change of local relative flat between pre- and post-gap star positions correlates with the star's flux step (Spearman -0.48). Top |dflat| quintile (> 0.45 %): median |z| 5.1, 74 % with |z| > 3; other quintiles 0.8-1.0 and 2-4 %. 74 % of candidates have |dflat| > 0.45 % vs 6 % of random stars.
- Per-star regressor = master flat smoothed with sigma 1.3 px sampled at the star's per-frame position (`night.npz` frame_x/frame_y): 169 candidates (14 % of production retained); null with the footprint shifted +60/+45 px: 945 (80 %).
- Candidates' flat-footprint modulation: median 1.30 % vs 0.12 % for all stars.
- Injection (2 % / 4 % depth, mag < -11, 1 h boxes): recovery 69.2 % -> 68.5 % overall, 56.6 % -> 65.7 % for high-modulation stars; median SNR -2 %.
- Nights 20251222 and 20251224 use the same master flat (mean of 21 frames from 5 nights).

## Controls (night 47)
| Variant | Candidates | Production retained |
|---|---|---|
| base | 1099 | 100 % |
| +fwhm | 1000 | 84 % |
| +fwhm, fza, sky, tr, am | 459 | 35 % |
| 5 / 17 white series | 929 / 793 | 79 % / 64 % |
| 5 random-walk series | 533 | 43 % |
| 5 block-permuted FWHM | 490 | 38 % |
| step@39 (gap) | 343 | 27 % |
| step elsewhere (12..70) | 542-1058 | 45-88 % |
| 6 / 10 / 20 CBVs | 558 / 355 / 191 | 46 / 29 / 15 % |
| 3 / 5 / 10 population residual PCs | 202 / 177 / 122 | 15 / 12 / 7 % |
| per-star circular-shift null | 124 | n/a |
| flat-footprint regressor | 169 | 14 % |
| flat-footprint null (+60/+45 px) | 945 | 80 % |

Variants with extra degrees of freedom should be read against the 17-white-series control (64 %).

## Night 46 (20251222)
Gap of 1225 s at frame 12 but no pointing jump above 4 px; only 6 % of candidate edges sit at the gap. Flat regressor: 151 candidates (60 % retained) vs 180 (73 %) for the null; candidate modulation 0.12 %, same as all stars. The cause of night 46's 182 candidates is not established.

## Fix options
1. Upstream (robo43, not inspected): decide whether the flat blobs are artifacts or real sensitivity (compare with sky/twilight flats and single-night dome flats); if artifacts, rebuild the master flat and reprocess.
2. PSF photometry (rerun needed): mask or down-weight stamp pixels with flat / local flat > ~1.04 (~0.36 % of pixels) at `scripts/psf/psfphot.py:259` / `:409` (weights `:116-121`). Only valid if the blobs are artifacts.
3. Search side (no rerun): add the per-star flat-footprint series as a nuisance row in `src/relphot/transit_search.py` (`cbv_rows`, ~line 971, before `search_one_star` ~line 988); gate it on modulation sigma > ~0.3-0.5 % to avoid spending a degree of freedom on every star (gated variant not tested). Needs relphot to read the master flat.

## Unverified
- Whether the flat blobs are artifacts or real, and why |k| > 1.
- The remaining 169 candidates after the flat regressor (top 6 cells still hold 60 %).
- The cause of night 46's candidates.
- Whether older (aperture) nights show the same effect, and whether the regressor removes real events on other nights (injections on night 47 only).
- The X_IMAGE 1-based-to-pixel offset (-1 chosen empirically).
