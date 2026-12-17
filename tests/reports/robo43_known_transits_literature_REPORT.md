# ROBO43 known-planet transits against the literature: WASP-4 b and WASP-145 A b (2026-12-15)

Draft for `tests/reports/robo43_known_transits_literature_REPORT.md`. Scripts, TAP downloads, small data extracts and figures: `tests/reports/robo43_known_transits_literature/` (copied from the scratch dir `/ssdsto1/data/mnt/wasp_lit/`, where the scripts' hard-coded paths point; fit pickles and the papers' PDFs were not kept). Our values are read from the relphot DB (read-only); every literature number comes from the NASA Exoplanet Archive TAP (queried 2026-12-15), from a paper whose text was read (arXiv PDFs), or from the Gaia DR3 / VizieR archives.

## Summary

**WASP-4 b (ROBO43 20250909, V, det 54).**

- **Timing is the strongest discrepancy, and it is shape-model dependent.** Our trapezoid tc is 9.6 ± 2.6 min after the TESS Sector 96 measurement of the *same transit* (BJD_TDB 2460928.60266 ± 0.00032, Winn & Stefánsson 2025), 9.4 ± 2.5 min after the published quadratic ephemeris (Başturk et al. 2025): +3.7σ with our quoted error. Our BJD_TDB conversion is correct to < 0.3 s (checked against astropy). With the literature shape fixed and a linear baseline the same data give tc within 3 min of TESS (−2.8 ± 2.5 min); the +9.6 min appears only with a free trapezoid and a constant (or step) baseline.
- **Shape.** Trapezoid fit: depth 3.23 ± 0.27 %, T14 1.58 ± 0.13 h. Expected from the literature model sampled and fitted the same way: depth 2.75 %, T14 2.14 h. T14 is 4.2σ (formal) or 1.9σ (white-noise Monte Carlo) short; depth 1.8σ / 1.5σ deep. The quoted ~2.4 % depth is k² (Rp/Rs squared), not the observed depth: the limb-darkened V-band peak depth is 2.90 % and TESS (SPOC) sees 2.71 %.
- **Which explanation the data support.** A real shorter transit is excluded by the literature and TESS; the data themselves cannot discriminate further. The night carries red noise at the 2–3 % level (target and pointing history below), the ingress side has only 50–55 % of the frames, and injecting the literature transit into 55 comparison-like stars of this night and fitting with the production code returns T14 ≤ 1.58 h in 7 % of stars, tc ≥ ours in 7 %, and a short-and-deep fit in 0 of 55. A shorter, deeper dip survives a linear baseline and a baseline step at the pointing jump (T14 1.77 ± 0.12 h), so a trend alone does not explain it (ΔBIC = +15 prefers it over the literature shape + step); correlated noise plus sparse ingress sampling reproduces it at the ≈ 2σ level and is the most economical reading, not a proof.
- **Quote:** a timing of limited use (systematic ±6 min between shape models, 3.7σ late against TESS in the production fit), depth ≈ 2.9–4 % with systematic ±0.6 pp, T14 not usable.

**WASP-145 A b (ROBO43 20250911, R, det 71160).**

- **Timing agrees.** O−C = -1.68 ± 1.30 min (-1.3σ) against Ivshina & Winn (2022).
- **The "shallow" depth is an artefact of the comparison.** The archive depth 1.16 % is Rp²/R*² (Hellier et al. 2019, Table 4) for a *grazing* transit (b = 0.97 ± 0.09). The observed depth is much smaller: 0.66 % (Kokori geometry) or 0.52 % (Hellier medians) after the same trapezoid fit. Our 0.97 ± 0.10 % is *deeper* than those by 3.2σ and 4.7σ; it agrees with the TESS SPOC depth 1.011 ± 0.023 % (−0.4σ). Peak depth is extremely sensitive to b for a grazing geometry (0.37–1.10 % for b = 1.00–0.80); our depth needs b ≈ 0.87 at k = 0.108, 1.1σ from the Hellier b.
- **T14 and ingress fraction agree** with the expectation (0.89 ± 0.08 h against 0.93 h; ingress 0.37 against 0.37).
- **Dilution by WASP-145 B is negligible in our photometry.** B (Gaia DR3 G = 13.34 against 11.36 for A, 5.17 arcsec) is a separate catalogue object and is fitted jointly in each stamp. Its light curve shows −0.22 ± 0.12 % of its own flux at A's transit shape, i.e. 3 ± 2 % of A's deficit leaks into B; the leak-corrected depth is 1.00 ± 0.10 %. Had B been unresolved, the undiluted depth would be 1.13–1.19 % (B/A = 0.16–0.22; scenario only).
- **Quote:** tc (σ ≈ 1.2 min formal; ≈ 5 min under the red-noise injection test), depth 0.97–1.00 ± 0.10 % in R, T14 0.89 ± 0.09 h. Do not compare with 1.16 %.

## Method

1. **Our measurements.** `relphot.transit_shape` rows det 54 and det 71160, `relphot.lightcurve` (median-ensemble, 459 and 300 points; 373 and 300 inside the fit window), `relphot.frame`, `relphot.night`, per-frame target position/FWHM/sky from `relphot/night.npz`. Both fits were reproduced to all digits by calling `relphot.db.analyze._fit_transit_shape` on the stored light curves (start values: det 54 from the search, tc 2460928.609707 / depth 0.031263 / 1.15 h; det 71160 from the user reprocess request (`extra.tc_guess`, `width_guess_h`), tc_guess 2460930.64353 / width 0.801 h). The fit window is |t − tc_start| ≤ max(1.5 w, w + 1 h), constant baseline, depth/T14/ingress fraction with ingress fraction = T12/T14 ∈ [0, 0.5].
2. **Bands and exposures.** WASP-4: `V-Bessell`, WASP-145: `R-Bessell` (night table), 30 s exposures at 31.7 s spacing, 0.528 arcsec/pixel assumed from FOCALLEN 2939 mm and 2×2 binning of a 3.76 µm sensor (assumption, not read from the headers).
3. **Time system.** `frame.bjd_tdb` was recomputed independently from DATE-OBS (taken as exposure start, UTC) + EXPTIME/2 + barycentric light-travel time (astropy 7.2, site from the header SITELAT/SITELONG, 1800 m assumed): the DB differs by −0.09 to +0.23 s on six test frames of the two nights. Literature ephemerides used are BJD_TDB (Başturk 2025, Winn & Stefánsson 2025, Ivshina & Winn 2022, Kokori 2023 per the papers and the archive's `pl_tsystemref`); Hellier et al. (2019) is HJD_UTC and was only used as a cross-check.
4. **Literature.** TAP `ps` (all rows) and `pscomppars` for both planets, plus the `toi` table (TOI-232.01, TOI-2206.01). Raw CSVs are in `tap/`. The two papers that carry the WASP-4 b timing curvature (Başturk et al. 2025, Winn & Stefánsson 2025) and the discovery paper of WASP-145 A b (Hellier et al. 2019) were read as arXiv PDFs.
5. **Model.** Quadratic limb-darkened transit (Mandel & Agol 2002 geometry) integrated numerically in `fitlib.py` (radial integration over the occulted annuli, 400-point Gauss–Legendre with a square-root end-point substitution; batman is not installed). Validated: uniform disc against the analytic overlap area to 1e-8, z = 0 limb-darkened case against `scipy.integrate.quad` to 1e-9, off-centre cases against a 4000² pixel grid to ≤ 2e-6 (z ≥ 0.05; the grid is the limit; 1e-7 or better for z ≥ 0.5). Exposure integration with 3 sub-samples over 30 s. Limb darkening: Claret & Bloemen (2011) quadratic coefficients, ATLAS, least-squares method, ξ = 2 km/s, [M/H] = 0, log g = 4.5, interpolated linearly in Teff between the 250 K grid nodes, filters Johnson V and R (the table's V/R are not specifically Bessell: assumption). WASP-4: Teff 5436 K → (u1, u2) = (0.538, 0.208) in V; WASP-145: Teff 4900 K → (0.547, 0.165) in R. Replacing them by Başturk's TESS-band values (0.343, 0.253) lowers the WASP-4 expected trapezoid depth from 2.75 to 2.60 %.
6. **Expected trapezoid.** The model is sampled at *our* frame times, with *our* errors, and fitted with the production fitter (same start values, window and bounds; the edge-completeness flag is switched off so ingress fraction and errors exist). Model tc is the literature prediction. 400 (WASP-4) / 300 (WASP-145) white-noise realisations (our errors × √χ²r) give σ_MC.
7. **Injection test.** The same model is multiplied into the light curves of the other stars of the same night with a comparable error (55 stars on night 4, errors 1.0–3.0 %; 66 on night 5, 0.3–0.8 %) and fitted with the production code; this includes the night's real correlated noise and frame sampling.

## Literature values and ephemeris choice

All values from the archive unless stated. `pl_refname` / `st_refname` are given as bibcodes.

| Parameter | WASP-4 b | ref | WASP-145 A b | ref |
|---|---|---|---|---|
| P (d) | 1.338231380 ± 1.9e-8 (linear term of the quadratic ephemeris) | Başturk 2025 Eq. 3 | 1.76903814 ± 2.7e-7 | Ivshina & Winn 2022 (2022ApJS..259...62I) |
| T0 (BJD_TDB) | 2456505.749138 ± 0.000029 (E = 0 of the quadratic ephemeris) | Başturk 2025 Eq. 3 | 2459037.77335 ± 0.00016 | Ivshina & Winn 2022 |
| quadratic term (d/cycle²) | −0.98 ± 0.12 × 10⁻¹⁰ | Başturk 2025 Eq. 3 | none | |
| T14 (h) | 2.1665 ± 0.0058 (0.09027 ± 0.00024 d) | Başturk 2025 (2025MNRAS.541..714B), archive default row | 0.9768 ± 0.0384 (0.0407 ± 0.0016 d) | Hellier 2019 (2019MNRAS.482.1379H) |
| δ = (Rp/R*)² (%) | 2.312 ± 0.018 | Başturk 2025 | 1.16 ± 0.26 (Table 4 ΔF = Rp²/R*² = 0.0116 ± 0.0026) | Hellier 2019 |
| Rp/R* | 0.15205 +0.00060/−0.00062 | Başturk 2025 | 0.108 ± 0.012 | Kokori 2023 (2023ApJS..265....4K) |
| b | 0.184 +0.048/−0.079 | Başturk 2025 | 0.97 ± 0.09 (grazing) | Hellier 2019 |
| a/R* | 5.411 +0.053/−0.050 | Başturk 2025 | 8.09 ± 0.09 (Kokori) / 8.74 ± 0.52 (archive default row, Hellier) / 8.31 (= b / cos i) | see text |
| i (deg) | 88.05 +0.85/−0.53 | Başturk 2025 | 83.3 ± 1.3 | Hellier 2019, Kokori 2023 |
| Teff (K) | 5436 ± 34 | Bonomo 2017 (2017A&A...602A.107B) | 4900 ± 150 | Hellier 2019 |
| log g | 4.472 ± 0.013 | Başturk 2025 | 4.65 ± 0.1 (text of the paper: 4.6 ± 0.2) | Hellier 2019 |
| [Fe/H] | −0.05 ± 0.04 | Bonomo 2017 | −0.04 ± 0.10 | Hellier 2019 |
| TESS SPOC depth / duration | 2.7137 ± 0.0084 % / 2.1561 ± 0.0086 h | TOI-232.01, archive `toi` table (TIC 402026209) | 1.0110 ± 0.0233 % / 1.0173 ± 0.0287 h | TOI-2206.01, archive `toi` table (TIC 381856447) |

**WASP-4 b ephemeris.** The period is changing apparently. Başturk et al. (2025) fit a quadratic ephemeris to 216 timings (Eq. 3: T = 2456505.749138(29) + 1.338231380(19) E − 0.98(12)×10⁻¹⁰ E²; Δ BIC = −52 against linear), which we use. Taken as an orbital decay it corresponds to dP/dt = 2a/P = −4.6 ± 0.6 ms/yr (derived by us from Eq. 3; the paper quotes its own Q'* ≈ 8×10⁴ from the same coefficient). Winn & Stefánsson (2025) show that the same curvature is explained by a ≈ 7 MJup companion at ≈ 8 AU (light-travel-time effect) without decay. The two readings give the same timing prediction inside the data span, so the choice does not change the O−C. As a model-independent cross-check we use the TESS Sector 96 transit time of the same transit (Winn & Stefánsson 2025, Table 3). The errors propagated from (T0, P, a) assume no covariance (none is published), so the ± 0.000148 d is approximate.

**Archive rows not used for WASP-4 b.** The Baluev et al. (2020, 2020MNRAS.496L..11B) row (T0 = 2455937.080285, P = 1.338231602 d, BJD_TDB) predicts 2460928.68416, 107.8 min after our tc and 117 min after the TESS Sector 96 time; its T0 falls 0.06 cycle away from any transit, so as tabulated in the archive it is not a mid-transit epoch, and it is excluded. The other archive ephemerides (`robo43_known_transits_literature/ephem_archive_rows.csv`) put our tc +1.1 to +19.8 min late; the precise post-2019 linear ones (Bouma 2019, Kokori 2022 and 2023, Ivshina & Winn 2022, 2022AJ....163..228P, 2025ApJ...993...78S, 2025PSJ.....6..300W) give +7.6 to +8.4 min, consistent with the quadratic-ephemeris and TESS comparisons.

**WASP-145 A b ephemeris.** Ivshina & Winn (2022): most recent precise linear ephemeris, reference epoch (2459037.77) inside the TESS data, BJD_TDB; Kokori et al. (2023) gives the same prediction to 0.0000003 d. Hellier et al. (2019) is HJD_UTC and is only used as a check. The archive's default row (Hellier) lists a/R* = 8.74 with i = 83.3°, which implies b = 1.02 and T14 = 0.675 h, inconsistent with the published b = 0.97 and T14 = 0.977 h; Kokori's a/R* = 8.09 with i = 83.3° reproduces T14 = 0.977 h and b = 0.944, so Kokori's geometry is the primary model, with the Hellier medians (k = √0.0116, b = 0.97, i = 83.3°, a/R* = b/cos i = 8.31) as the second variant.

## Timing (O−C)

| Planet | Reference ephemeris | Predicted mid-transit (BJD_TDB) | σ pred (d) | Cycle | Ours − predicted (min) | σ combined (min) | z |
|---|---|---|---|---|---|---|---|
| WASP-4 b | TESS S96, measured same transit (Winn & Stefánsson 2025, Table 3) | 2460928.602660 | 0.00032 | 3548 | 9.59 | 2.57 | 3.7 |
| WASP-4 b | Başturk 2025 quadratic (Eq. 3) | 2460928.602778 | 0.000148 | 3305 | 9.42 | 2.54 | 3.7 |
| WASP-4 b | Sodickson & Grunblatt 2025 (archive row, linear, time system "BJD") | 2460928.603570 | 0.000053 | 3829 | 8.28 | 2.53 | 3.3 |
| WASP-4 b | Ivshina & Winn 2022 (archive row, linear) | 2460928.603497 | 0.000084 | 3252 | 8.38 | 2.54 | 3.3 |
| WASP-4 b | Kokori 2023 (archive row, linear) | 2460928.603698 | 0.000082 | 3579 | 8.09 | 2.54 | 3.2 |
| WASP-4 b | Winn & Stefánsson 2025 (archive row: tc,1 and P1 of the LTTE model, LTTE term not applied) | 2460928.603706 | 0.000088 | 3548 | 8.08 | 2.54 | 3.2 |
| WASP-145 A b | **Ivshina & Winn 2022 (adopted)** | 2460930.644160 | 0.000330 | 1070 | -1.68 | 1.30 | -1.3 |
| WASP-145 A b | Kokori 2023 (archive row, linear) | 2460930.644160 | 0.000337 | 1414 | -1.68 | 1.30 | -1.3 |
| WASP-145 A b | Hellier 2019 (HJD_UTC, not converted) | 2460930.643271 | 0.001866 | 2310 | -0.40 | 2.95 | -0.1 |

Ours: WASP-4 b tc = 2460928.609318 ± 0.001759 (det 54); WASP-145 A b tc = 2460930.642994 ± 0.000837 (det 71160). Predictions are T0 + E P (+ a E²) with independent errors, which ignores the T0–P covariance.

The linear-ephemeris rows for WASP-4 b predict 1.2–1.4 min later than the TESS measurement because they extrapolate over the curvature; all predictions lie within 1.5 min of one another and 8–10 min before our tc.

## WASP-4 b: shape

Model: Başturk et al. (2025) k = 0.15205, a/R* = 5.411, i = 88.05° (b = 0.184), P = 1.3382314 d, V-band LD. It gives T14 = 2.1661 h (paper: 0.09027 d = 2.1665 h), T12/T14 = 0.1374 (paper: τ = 0.01240 d → 0.1374) and a peak depth of 2.904 % against k² = 2.312 %. Expected trapezoid: model at the Başturk tc, sampled at our 459 timestamps.

| Parameter | Ours (det 54) | Literature (ref) | Expected trapezoid from the literature model | Difference ours − expected (σ formal / σ Monte Carlo) |
|---|---|---|---|---|
| tc (BJD_TDB) | 2460928.609318 ± 0.001759 | 2460928.602778 ± 0.000148 (Başturk 2025 quad.); 2460928.60266 ± 0.00032 (TESS S96) | 2460928.602552 | 9.7 min (3.8 / 2.1) |
| depth (%) | 3.23 ± 0.27 | k² = 2.312 ± 0.018 (Başturk 2025; not the observed depth); TESS SPOC 2.714 ± 0.008 (TOI-232.01); model peak in V 2.90 | 2.75 (σ_MC 0.32) | 0.48 pp (1.8 / 1.5) |
| T14 (h) | 1.58 ± 0.13 | 2.1665 ± 0.0058 (Başturk 2025); 2.156 ± 0.009 (TOI-232.01) | 2.14 (σ_MC 0.29) | -0.55 h (-4.2 / -1.9) |
| ingress fraction T12/T14 | 0.27 ± 0.06 | 0.1374 ± 0.0037 (τ / T14, Başturk 2025) | 0.20 (σ_MC 0.09) | 0.07 (1.1 / 0.8) |
| χ²_red, points | 1.33, 373 | | | |

Monte Carlo probabilities under the literature shape and white noise: P(T14 ≤ 1.58 h) = 0.035; P(depth ≥ ours) = 0.155; P(tc ≥ ours) = 0.030. The MC spread of tc (4.6 min, 1.8 × formal) and T14 (0.29 h, 2.2 ×) exceeds the formal errors of the production fit (depth 1.2 ×, ingress 1.4 ×), because the trapezoid fit with a free constant baseline is partly degenerate on this sampling.

![WASP-4 b](robo43_known_transits_literature/fig_wasp4b.png)

### Refits (diagnostic a, b)

Window and data as production (373 points, |t − 2460928.6097| ≤ 2.15 h). `lit` = literature LD shape with free tc and a depth scale (scale 1 = 2.904 % peak), T14 and ingress fixed at the model values. `trap` = free trapezoid. Baseline polynomial in time (order 0, 1, 2) and optionally a step at the telescope pointing jump (below). tc column: minutes after the TESS S96 time. BIC = χ² + k ln n; errors from the Jacobian × max(1, √χ²r).

| Model | n par | χ² | BIC | tc − TESS (min) | depth (%) | T14 (h) | ingress | baseline |
|---|---|---|---|---|---|---|---|---|
| production: trapezoid + const | 5 | 489.3 | 519.0 | 9.6 ± 2.5 | 3.23 ± 0.27 | 1.59 ± 0.13 | 0.28 ± 0.06 | 1.0079 |
| literature shape + const | 3 | 527.1 | 544.9 | -0.4 ± 2.8 | 2.86 ± 0.25 | 2.166 (fixed) | 0.137 (fixed) | 1.0084 |
| literature shape + linear | 4 | 475.5 | 499.1 | -2.8 ± 2.5 | 3.18 ± 0.25 | 2.166 (fixed) | 0.137 (fixed) | 1.0113, -0.1337 |
| literature shape + quadratic | 5 | 469.8 | 499.4 | -1.9 ± 2.3 | 3.61 ± 0.38 | 2.166 (fixed) | 0.137 (fixed) | 1.0158, -0.1329, -1.0000 |
| free trapezoid + linear | 6 | 443.2 | 478.8 | 3.4 ± 2.6 | 3.83 ± 0.33 | 1.80 ± 0.15 | 0.38 ± 0.05 | 1.0105, -0.1296 |
| free trapezoid + quadratic | 7 | 439.3 | 480.7 | 3.8 ± 2.3 | 4.22 ± 0.42 | 1.84 ± 0.16 | 0.38 ± 0.05 | 1.0145, -0.1286, -0.9314 |
| literature shape + const + step | 4 | 445.8 | 469.5 | 2.6 ± 1.9 | 3.92 ± 0.26 | 2.166 (fixed) | 0.137 (fixed) | 1.0187; step -2.18 ± 0.27 % |
| literature shape + linear + step | 5 | 445.7 | 475.3 | 2.4 ± 2.1 | 3.89 ± 0.28 | 2.166 (fixed) | 0.137 (fixed) | 1.0185, -0.0082; step -2.09 ± 0.43 % |
| free trapezoid + const + step | 6 | 418.4 | 453.9 | 9.9 ± 2.0 | 4.09 ± 0.27 | 1.77 ± 0.12 | 0.29 ± 0.05 | 1.0171; step -2.02 ± 0.26 % |
| free trapezoid + linear + step | 7 | 418.3 | 459.8 | 9.8 ± 2.1 | 4.08 ± 0.29 | 1.76 ± 0.12 | 0.29 ± 0.05 | 1.0170, -0.0045; step -1.97 ± 0.41 % |

The quadratic coefficient of the quadratic-baseline fits reaches or approaches its bound (−1 d⁻²) and those two rows are poorly determined; they are listed for completeness.

The step is a free offset of the baseline for frames after the pointing jump at BJD 2460928.66164 (1.415 h after the TESS tc), where the target moves by −376 px in x and +342 px in y between consecutive frames (the other steps of the night are ≤ 16 px); the target drifts 432 × 416 px over the night (unguided).

### Residual correlations (diagnostic c)

Pearson r of the fit residuals with frame properties (373 points; p in brackets; points are correlated, so p is optimistic):

| Residuals of | airmass | FWHM | target x | target y | sky | time |
|---|---|---|---|---|---|---|
| trapezoid + const (production) | +0.25 (8e-7) | +0.22 (2e-5) | +0.14 (9e-3) | −0.19 (2e-4) | −0.02 | −0.29 (9e-9) |
| literature shape + linear | −0.01 | +0.13 (0.015) | +0.12 (0.019) | −0.13 (0.010) | 0.00 | −0.04 |
| free trapezoid + linear | 0.00 | +0.10 (0.063) | +0.11 (0.035) | −0.12 (0.021) | −0.04 | −0.03 |

Frame coverage (frames kept in the light curve against frames taken, relative to the predicted tc): [−1.0, −0.5) h 28/56, [−0.5, 0.0) h 31/56, elsewhere 79–98 %. The frame-quality cuts therefore remove half of the epochs in the ingress half of the transit (the literature ingress is at −1.08 h) and gaps in the light curve sit near −1.0 h and from −0.4 to −0.15 h.

Other stars on the same night, over the same window, give a linear-slope scatter of 0.094 /d (rms; mean +0.04 /d, N = 55, errors 1–3 %). Our target's literature-shape fit needs −0.13 /d, and 5–8 % of the comparison-like stars have a slope that negative, 15–17 % have |slope| ≥ 0.134 /d (`w4_star_slopes.csv`).

### Injection into comparison-star light curves

Literature model at the TESS tc multiplied into 55 comparison-like stars of night 4; production trapezoid fit, same start values.

| Quantity | recovered median | rms | ours | fraction of stars at least as extreme as ours |
|---|---|---|---|---|
| tc − injected (min) | -6.4 | 9.5 | 9.6 | 0.073 (tc later) |
| depth (%) | 3.83 | 1.47 | 3.23 | 0.636 (deeper) |
| T14 (h) | 2.49 | 0.67 | 1.58 | 0.073 (shorter) |
| T14 ≤ ours and depth ≥ ours | | | | 0 / 55 |

The production fit on this night is therefore far noisier than its formal errors (tc rms 9.5 min against 2.5 min quoted; T14 rms 0.67 h against 0.13 h) and biased towards deeper, longer fits for an injected transit (median 3.8 % and 2.5 h for 2.9 % and 2.17 h injected).

### Cross-talk with the companion row (obj 2485)

Obj 2485 (same Gaia id as the target, 2.14 arcsec away, 4.1 mag fainter, flux ratio 0.025; probably a source added by the PSF stage from the residual image, origin not checked; det 54 carries `transit_shared_partner` = 132 and `transit_shared_sep_arcsec` = 2.14) shows a brightening with the literature transit shape whose amplitude is −16 ± 3 times the literature depth (a linear-baseline fit; +47 % of its own flux, i.e. +1.5 ± 0.3 × 10³ counts against a target deficit of 3.9 ± 0.3 × 10³ counts), and its flux anticorrelates with the target's in the window (r = −0.77). The summed flux has an amplitude 0.65–0.72 ± 0.11 of the literature depth, against 1.02–1.05 ± 0.08 for the target alone. A joint-fit partition error between the two rows is therefore possible, but the sum is not consistent with the literature either, so we cannot attribute the excess depth to it. Not resolved here.

### What the data support (WASP-4 b)

1. **Not a simple trend.** A linear or quadratic baseline, and a step at the pointing jump, improve χ² by 46–81 (against 489.3 for the production fit and 527.1 for the literature shape + const) but leave the free trapezoid short (1.76–1.80 h, 2.4–3.4σ below 2.166 h) and deep (3.8–4.1 %); with the step the tc stays +9.8 to +9.9 min (+3.4 min with a linear baseline and no step).
2. **The literature shape is acceptable with a slope or step**, but then needs a depth 1.1–1.35 × the literature peak (3.2–3.9 %) and ΔBIC = +15 against the free trapezoid with step; tc then agrees with TESS (−2.8 to +2.6 min).
3. **Red noise and sampling decide it.** The night's comparison stars scatter by 9.5 min in tc and 0.67 h in T14 under the same fit; the observed T14 and tc deviations are each at the 7 % level, jointly with the depth excess rare (0/55), i.e. roughly 2σ in total. The residuals still correlate with target x/y at |r| ≈ 0.1–0.2, and the flux jumps by about 2 % at the 376-px pointing jump, so position-dependent flat-field or PSF systematics of that size are present in this night.
4. A genuinely shorter transit is excluded by the literature (T14 = 2.1665 ± 0.0058 h in Başturk 2025, 2.156 ± 0.009 h in TESS SPOC), so the T14 discrepancy is attributed to our data.

## WASP-145 A b: shape and dilution

Models (R-band LD (0.547, 0.165), tc = Ivshina & Winn prediction, P = 1.7690381 d):

| Variant | k | a/R* | b | T14 model (h) | peak depth (%) | expected trapezoid: depth (%) / T14 (h) / ingress |
|---|---|---|---|---|---|---|
| Kokori2023 (k=0.108, a/R=8.09, i=83.3) | 0.1080 | 8.09 | 0.944 | 0.977 | 0.68 | 0.66 / 0.93 / 0.37 |
| Hellier2019 medians (k=sqrt(0.0116), b=0.97, i=83.3 -> a/R=b/cos i) | 0.1077 | 8.31 | 0.970 | 0.876 | 0.53 | 0.52 / 0.83 / 0.38 |

| Parameter | Ours (det 71160) | Literature (ref) | Expected trapezoid, Kokori geometry | Difference (σ formal / σ MC) | Expected trapezoid, Hellier medians | Difference (σ formal / σ MC) |
|---|---|---|---|---|---|---|
| tc (BJD_TDB) | 2460930.642994 ± 0.000837 | 2460930.644160 ± 0.000330 (Ivshina & Winn 2022) | 2460930.644148 | -1.7 min (-1.4 / -0.9) | 2460930.644145 | -1.7 min (-1.4 / -0.7) |
| depth (%) | 0.97 ± 0.10 | k² = 1.16 ± 0.26 (Hellier 2019; not the observed depth); TESS SPOC 1.011 ± 0.023 (TOI-2206.01) | 0.66 (σ_MC 0.10) | 0.31 pp (3.2 / 3.2) | 0.52 (σ_MC 0.10) | 0.46 pp (4.7 / 4.4) |
| T14 (h) | 0.89 ± 0.08 | 0.9768 ± 0.0384 (Hellier 2019); 1.017 ± 0.029 (TOI-2206.01) | 0.93 (σ_MC 0.12) | -0.05 h (-0.5 / -0.4) | 0.83 (σ_MC 0.16) | 0.05 h (0.6 / 0.3) |
| ingress fraction | 0.37 ± 0.06 | undefined (grazing: T12 = T34 not discernible, Hellier 2019) | 0.37 (σ_MC 0.12) | -0.01 (-0.1 / -0.1) | 0.38 (σ_MC 0.13) | -0.01 (-0.2 / -0.1) |
| χ²_red, points | 1.09, 300 | | | | | |

Like-for-like with the literature headline numbers (not trapezoid-expected): depth against 1.16 ± 0.26 %: −0.7σ; against TESS SPOC 1.011 ± 0.023 %: −0.4σ; T14 against 0.9768 ± 0.0384 h: −1.0σ; against TESS 1.017 ± 0.029 h: −1.5σ.

**Why the literature depth is a poor yardstick.** The transit is grazing (no T23). For k = 0.108 and a/R* = 8.09, the peak depth in R changes with b as: b = 0.80: 1.10 %; 0.85: 1.02 %; 0.90: 0.90 %; 0.944: 0.68 %; 0.97: 0.54 %; 1.00: 0.37 % (T14 = 1.29, 1.20, 1.09, 0.98, 0.90, 0.80 h). With the published b = 0.97 ± 0.09 the observed depth ranges from ≈ 0.4 % (b = 1.0) to ≈ 1.0 % (b = 0.88); the headline 1.16 % is k², which is not the depth of a limb-darkened grazing transit (a central transit is deeper than k², a grazing one much shallower). The TESS SPOC depth (1.011 %) and T14 (1.017 h), which come from a fit to the TESS photometry, are the better empirical comparison (TESS band is redder; the difference in limb darkening is not corrected). Our depth requires b ≈ 0.874 at k = 0.108 (T14 = 1.15 h), 1.1σ below Hellier's b; our T14 prefers b ≈ 0.97–0.98, so the depth–duration pair is only marginally consistent with one geometry, as expected from the large errors.

**Refit with the literature shape.** With Kokori geometry fixed and free tc, depth scale and a constant baseline: χ² = 325.0 (3 parameters) against 322.9 (production trapezoid, 5 parameters), depth scale 1.45 ± 0.12 (peak 0.99 %), tc −1.7 min against Ivshina & Winn. With Hellier medians: scale 1.93 ± 0.16. A linear baseline lowers χ² by 15.6 (BIC −10) and leaves the scale at 1.49 ± 0.12. The injection test (Kokori model injected into 66 stars of night 5, errors 0.3–0.8 %) recovers depth 0.58 ± 0.28 %, T14 0.79 ± 0.26 h, tc rms 5.0 min; a depth as large as ours occurs in 0.045 of the stars (3/66). So the depth excess over the Kokori-geometry expectation is real at about 2σ once red noise is included (3.2σ formal), and is within what the literature's own b uncertainty allows.

![WASP-145 A b](robo43_known_transits_literature/fig_wasp145b.png)

### Dilution by WASP-145 B

| Quantity | Value | Source |
|---|---|---|
| A: Gaia DR3 6458529931463278848 | G = 11.363, BP = 11.909, RP = 10.662 (BP−RP = 1.247) | Gaia DR3 via ESA archive TAP (`gaiadr3.gaia_source`), cone 0.004 deg |
| B: Gaia DR3 6458529931463278976 | G = 13.344, BP = 14.399, RP = 12.302 (BP−RP = 2.097) | same |
| Separation, B − A | 5.17 arcsec (Gaia, epoch 2016.0 positions); 5.14 ± 0.01 arcsec, PA −5.04 ± 0.13° (Hellier 2019, EulerCAM z′) | Gaia; Hellier 2019 |
| Same parallax (10.97 vs 10.93 mas) and proper motion | physically associated (Hellier: "likely") | Gaia DR3 |
| ΔG, ΔRP, Δz′ | 1.981, 1.640 mag; 1.407 ± 0.009 mag | Gaia; Hellier 2019 |
| relphot catalogue | B is obj 2760 (separate object, `neighbour_sep_arcsec` 5.139 for both); instrumental mean_mag difference 2.195 mag | relphot DB |
| Flux ratio B/A in R | 0.16 (ΔG) to 0.22 (ΔRP): bracket for R, since B is redder (R is between G and RP) | computed |

- **Resolved and fitted jointly.** The PSF photometry (`scripts/psf/psfphot.py`) fits every catalogue source in the stamp at once and keeps only the primary's flux; B at 5.1 arcsec (≈ 10 px with the assumed scale, ≈ 4 FWHM) is far outside the 4 arcsec neighbour flag. The photometric dilution by B is then only the PSF-fit cross-talk.
- **Cross-talk measured.** Fitting A's transit shape (tc, T14, ingress fixed to our fit) to B's light curve gives −0.0022 ± 0.0012 of B's flux (B flux 50 574, A flux 382 090 counts): 113 ± 62 counts of A's 3721-count deficit appear as a brightening of B, 3.0 ± 1.7 %. If that is mis-partitioned flux, A's deficit rises by that amount: depth 0.974 % → 1.003 % (± 0.096 % statistical, ± 0.017 % from the leak).
- **Scenario, B unresolved.** If B's light were wholly inside A's measurement, the undiluted depth would be 0.974 % × (1 + B/A) = 1.13–1.19 % (B/A = 0.16–0.22; Hellier's z′ ratio 0.27 would give 1.24 %). Not our case, but this is the number to use for a comparison with aperture photometry that includes B (e.g. large-aperture survey photometry; Hellier's July 2015 EulerCAM light curve is such a case and was corrected there).
- The literature depth is for A alone: Hellier et al. used small apertures excluding B for most follow-up and corrected the one two-star aperture for dilution. The NEIGHBOUR_BLEND flag on the search detection (det 84, superseded by 71160) therefore reflects B's presence (obj 2762 `neighbour_sep_arcsec` 5.14), not a measured flux blend.

## Overall verdict

| Parameter | WASP-4 b | WASP-145 A b |
|---|---|---|
| tc | disagrees: +9.6 ± 2.6 min against TESS (3.7σ formal, ≈ 1.5–2σ with injection- or MC-calibrated errors); ranges −2.8 to +9.9 min over shape models | agrees: -1.7 ± 1.3 min |
| depth | observed 3.2 ± 0.3 % (up to 4.1 % with baseline terms) against an expected trapezoid 2.75 %: +1.8σ formal, +1.5σ MC; the 2.4 % in earlier notes is k², not comparable | observed 0.97 ± 0.10 % against 0.66 % (Kokori geometry) / 0.52 % (Hellier medians): deeper at 3σ formal, ≈ 2σ with red noise; agrees with TESS 1.011 ± 0.023 % |
| T14 | disagrees: 1.58 ± 0.13 h against 2.166 h (−4.2σ formal; −1.9σ MC; 7 % of injected stars); most plausibly red noise and sparse ingress | agrees: 0.89 ± 0.09 h against 0.93 h expected, 0.98 h (Hellier), 1.02 h (TESS) |
| ingress fraction | agrees (0.27 ± 0.06 against 0.20; physical 0.137) | agrees (0.37 ± 0.06 against 0.37); undefined in the literature |
| dilution | none known; a faint PSF companion 2.1 arcsec away exchanges flux (see above) | B resolved; leak 3 ± 2 %; corrected depth 1.00 % |

**What can honestly be quoted.**

- **WASP-145 A b:** mid-transit BJD_TDB 2460930.64299 ± 0.00084 (formal; ≈ ± 0.0035 d = 5 min if the red-noise injection scatter is taken as the error), O−C = −1.7 ± 1.3 min against Ivshina & Winn 2022; R-band trapezoid depth 0.97 ± 0.10 % (1.00 % after the 3 % PSF-leak correction), T14 0.89 ± 0.09 h. The measurement is consistent with TESS (1.011 ± 0.023 %, 1.017 ± 0.029 h). Do not describe the depth as shallower than literature.
- **WASP-4 b:** a detection of a 3 % transit at SNR 11.9 with timing and duration affected by correlated noise. If a timing is quoted, give the range over baseline models and the TESS-referenced offset (+9.6 ± 2.6 min with the production fit, −2.8 ± 2.5 min with the literature shape and a linear baseline) and flag the unguided 376-px pointing jump. T14 should not be quoted as a measurement. The depth should be quoted with a ±0.6 pp systematic (2.75–4.1 % over the baseline models).
- The ROBO43 clock is not verified independently (see below); a +9.6 min offset on one night cannot be separated from a clock offset without a second night or a check of DATE-OBS against GPS/NTP, but the WASP-145 night two days later has O−C = −1.7 ± 1.3 min, which argues against a constant clock error (it does not exclude a night-dependent one).

## Not verified

- ROBO43 DATE-OBS: assumed to be UTC at exposure start (the DB uses start + EXPTIME/2); the observatory clock accuracy was not checked. The WASP-145 night (−1.7 ± 1.3 min) is the only internal timing check.
- Pixel scale 0.528 arcsec/px and the site height are assumptions (headers carry no pixel scale or altitude).
- Limb darkening: Claret & Bloemen (2011) Johnson V/R used for Bessell V/R, log g 4.5 and [M/H] 0 (grid values) for stars with log g 4.47 / 4.65 and [Fe/H] −0.05 / −0.04; the TESS-band coefficients would change the WASP-4 expected depth by −0.15 pp. For the grazing WASP-145 transit a 0.1 change in u1 was not tested.
- Ephemeris errors are propagated with no T0–P (–a) covariance. The Winn & Stefánsson (2025) LTTE ephemeris was not evaluated (the time origin of the β polynomial is not stated in the text read); the TESS S96 timing is used instead. Sodickson & Grunblatt (2025) was used only through the archive row; its paper was not read.
- The TESS S96 time (Table 3 of Winn & Stefánsson) is a time of conjunction measured by those authors from the SPOC 120 s light curve with the procedure of Ivshina & Winn (2022a); we did not refit the TESS data. The TOI depth/duration are SPOC DV values from the archive `toi` table (not re-derived).
- WASP-145 b/k: published posteriors are not Gaussian for a grazing transit; the model variants are median-parameter sets, not a posterior sample. The archive a/R* = 8.74 (Hellier row) appears inconsistent with the paper's own b and i and was not used.
- Dilution of A by faint, unresolved neighbours other than B (e.g. beyond Gaia) is not assessed. Cross-talk with obj 2485 on the WASP-4 night is quantified but not resolved (no refit without the companion row was run).
- Injection tests use comparison-like stars of the same night but include variable stars (not excluded); the star counts (55, 66) limit the quoted tail fractions to ±5 %.
- Nothing in the DB, repo or the FITS files was modified; frame headers were read only.

## References

- Başturk Ö. et al. 2025, MNRAS 541, 714, "The orbit of WASP-4 b is in decay", bibcode 2025MNRAS.541..714B, doi 10.1093/mnras/staf1009, arXiv:2506.15022 (v2 read: Eq. 3, Table 4, Table 6).
- Winn J. N. & Stefánsson G. 2025, PSJ 6, 300, "Orbital decay candidates reconsidered: WASP-4 b is not decaying and Kepler-1658 b is not a planet", bibcode 2025PSJ.....6..300W, arXiv:2510.05229 (v4 read: Table 1, Table 3, Fig. 1).
- Sodickson M. & Grunblatt S. 2025, ApJ 993, 78, bibcode 2025ApJ...993...78S (archive row only).
- Ivshina E. S. & Winn J. N. 2022, ApJS 259, 62, bibcode 2022ApJS..259...62I (archive rows).
- Kokori A. et al. 2023, ApJS 265, 4, bibcode 2023ApJS..265....4K (ExoClock; archive rows).
- Hellier C. et al. 2019, MNRAS 482, 1379, "New transiting hot Jupiters discovered by WASP-South, Euler/CORALIE and TRAPPIST-South", bibcode 2019MNRAS.482.1379H, arXiv:1803.02224 (Table 4, Sect. 7).
- Bonomo A. S. et al. 2017, A&A 602, A107, bibcode 2017A&A...602A.107B (WASP-4 Teff, [Fe/H]; archive default stellar row).
- Claret A. & Bloemen S. 2011, A&A 529, A75, bibcode 2011A&A...529A..75C, VizieR J/A+A/529/A75 (table-af; doi 10.26093/cds/vizier.35290075), read through the CfA VizieR mirror.
- Mandel K. & Agol E. 2002, ApJ 580, L171 (model geometry; implemented numerically here).
- Gaia Collaboration (Vallenari A. et al.) 2023, A&A 674, A1, Gaia DR3, `gaiadr3.gaia_source` via the ESA Gaia archive TAP.
- NASA Exoplanet Archive (Akeson et al. 2013, PASP 125, 989), TAP tables `ps`, `pscomppars`, `toi`, queried 2026-12-15: TOI-232.01 (TIC 402026209), TOI-2206.01 (TIC 381856447).
- Wilson D. M. et al. 2008, ApJ 675, L113 (WASP-4 b discovery; archive `disc_refname`).

## Files (scratch, `/ssdsto1/data/mnt/wasp_lit/`)

`extract.py` (DB read), `fitlib.py` (production-fit wrapper, Mandel–Agol numerical model), `models.py` (parameters, LD), `ephem.py`, `mc_expect.py`, `make_numbers.py` (+ `numbers.json`), `diag_w4.py`, `diag_w4_c.py`, `diag_w4_step.py`, `inject_w4.py`, `inject_w145.py`, `w145_expect.py`, `make_figs.py`, `make_report.py`; data `tap/*.csv`, `lit/*` (papers, Gaia, Claret tables), `w4_injection.csv`, `w145_injection.csv`, `w4_star_slopes.csv`; figures `fig_wasp4b.png`, `fig_wasp145b.png`.
