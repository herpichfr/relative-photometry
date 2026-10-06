# T80S master-flat cross-mode compatibility (Mode 0 vs Mode 5)

Date: 2026-10-06. Analysis only; no repository or permanent data was modified.
Code: robo43 commit 64a004c, run from a `git archive` snapshot (`robo43 reduce`, calibration only).
All scratch lived under `/ssdsto1/data/mnt/flatxmode` and was deleted after the numbers were recorded.

## 1. Question and answer

Can a Mode 0 flat flat-field Mode 5 data, and vice versa?

**No, not as-is.** The normalised flats differ by tile-to-tile steps of 0.65 % rms (up to 1.3 %) at the amplifier boundaries once the gain-independent (ADU) flats are compared. The same-mode baseline is 0.01–0.04 %.
- The cause is that the per-tile gain pattern differs between the modes, and robo43's per-tile PTC gains (0.5–1.1 % rms error) cannot absorb it.
- After a per-tile continuity renormalisation the residual is 0.03–0.12 % (leave-one-out transfer error 0.03 %), which is well inside 0.2 %.
- Large-scale and pixel-scale compatibility could not be tested, because no filter has flats in both modes (see section 3).

## 2. Data used

### 2.1 Inventory (raw headers, `/mnt/sto01/T80S/raw`, nights 20250531-20250629 = Mode 0, 20251027-20260121 = Mode 5)

| Mode | PG5_1 / PG5_2 / PG0_50 | sky-flat filters | sky flats | OBJECT filters |
|---|---|---|---|---|
| 0 | 17 / 0 / -13 V | G only | 11 (20250605: 4, 20250620: 7) | G only (20250610: 59, 20250629: 32 TOO frames) |
| 5 | 68 / 1 / +0.1 V | R only | 99 on 21 nights (see 2.2) | R only (all science nights) |

- **No filter is shared.** No Mode 5 night has G flats or G science, and no Mode 0 night has R flats or R science.
- Header caveat: at commit 64a004c, robo43 repaired PG5_2=0 -> 1 from PG0_4 (CCD read time), so both modes fell in the same `('UNKNOWN', 1.0, 1)` gain group. They were never mixed here because each master was built per mode in its own calibdir. Since robo43 74d8339 that repair is removed: `[instrument.readout_mode_rule]` sets readout_mode mode0/mode5 from PG0_50/PG5_1/PG5_2, so the modes are separate calibration and gain groups.
- Bias frames exist for filters U/Z/R/F410/F861/... and are filter-independent.

### 2.2 Inputs of the masters (never mixing modes)

Bias: Mode 0 = 22 frames (20250608 + 20250609, as in the production master). Mode 5 = 22 R-filter ZERO frames (20251209 + 20251210). The same bias was used for every master of a mode.

| Master | Flats combined (accepted) | K (e-/ADU) |
|---|---|---|
| M0_all | 20250605 (4) + 20250620 (7); 10 accepted, 1 rejected by level cut | 2.0618 mean of tiles (summary 2.0596) |
| M0_0605 | 20250605, 4 flats, no gain measurable ("no usable flat pair"), master is in ADU | - |
| M0_0620 | 20250620, 6 accepted of 7 | 2.0618 |
| M0_0605g | 20250605, with 20250620 gain file | 2.0618 |
| M5_20251027 / 1111 / 1121 / 1202 / 1217 / 1224 / 20260104 | 8 / 6 / 5 / 10 / 7 / 8 / 8 | 0.9276 / 0.9493 / 0.9358 / 0.9528 / 0.9573 / 0.9495 / 0.9438 |
| M5_pool | 1202 + 1217 + 1224 + 0104 = 33 flats (best S/N) | 0.9507 |

- Settings: `[calib] flat_min_level_frac = 0.15` (as in the 20250610 production run), `robo43 reduce` with only bias + sky-flat files, so no pooling and no science.
- Reproduction check: the M0_all master reproduces the production `master_flat_G_dome.fits` (std of the ratio 0.026 %, max 0.1 %, same 10 accepted / 1 rejected). The difference comes from the bias-limited gain measurement.
- M0 gain: only 20250620 yields a PTC gain (one flat pair per tile). 20250605 does not, so every Mode 0 e- master carries one single-pair gain set.
- M5 summary gain varies by 3.3 % between nights (0.9276-0.9573).

## 3. Method

1. **Masters.** Per mode, per night, plus pooled masters (above). Each is the robo43 normalised master flat (electrons with its own per-tile PTC gains, normalised by the central median).
2. **ADU version.** `ADU = master_e / tile gain`, renormalised. Exact, because the conversion is per-tile and the clipping is scale-free. Used for the gain-independent test. M0_0605 is natively ADU.
3. **Ratio images.** Mode 0 / Mode 5, each normalised, ratio renormalised.
4. **Tile geometry.** 8 x 2 tiles of 1152 x 4616 px in the 9216 x 9232 trimmed frame. The step profile peaks exactly at 1152·k and 4616.
5. **Boundary step.** Median in 16-px strips on both sides (64-px margin along the boundary). Gradient-corrected: step = R0 - L0 - 0.5(R1-R0) - 0.5(L0-L1), with R1 and L1 the next 16-px strips. 14 vertical + 8 horizontal boundaries. **Null control:** the same estimator at 32 pseudo-boundaries (tile centres, mid-tile rows). Null rms is 0.007-0.015 % within a mode and 0.03-0.05 % cross-filter.
6. **Per-tile median** of the ratio (16 values), in percent. This mixes steps with the real illumination gradient, so the boundary step is the primary tile metric.
7. **Large-scale.** 64-px block medians, Gaussian sigma = 2 blocks, smoothed within each tile. Two numbers: peak-to-peak of the 0.5-99.5 percentile of the full smooth map, and peak-to-peak within a tile after removing the tile median (median over tiles).
8. **Pixel-scale.** Robust (MAD) rms of ratio minus 33 x 33 mean filter, excluding 20 px around boundaries. Expected rms = sqrt(1/(n_A·L_A) + 1/(n_B·L_B)), with L the master normalisation level in electrons and n the combined frames (Poisson only). Excess = sqrt(obs² - exp²).
9. **Tile continuity factors.** The 22 gradient-corrected steps are fitted by a least-squares log-multiplicative per-tile factor f_t (16 unknowns, 22 constraints). **The fit residual (0.03 % rms) equals the null floor, so the steps are pure per-tile factors.** f_t for an ADU flat is the relative true tile gain.
10. **Transfer test.** The M0 -> M5 correction rho_t = mean log f(M5) - mean log f(M0) is estimated leaving out the night(s) under test, then compared with that pair's measured factors. This shows whether a tabulated correction transfers to unseen flats.

**Pairs run (21 same-mode M5 pairs, 1 same-mode M0 pair, 15 cross-mode pairs in ADU):**

| Pair set | Pairs | Domains |
|---|---|---|
| Baseline M0 | M0_0605 / M0_0620 | ADU; e- via M0_0605g (shared gain set) |
| Baseline M5 | all 21 pairs of 7 nights | ADU; e- with independent PTC gains per night; renormalised |
| Cross | M0_0605 and M0_0620 against 7 M5 nights, plus M0_all / M5_pool | ADU (15 pairs); e- (8 pairs, M0_0620 and M0_all only; M0_0605 has no PTC gain); renormalised (15 pairs) |

## 4. Metrics: cross-mode vs same-mode baseline

Values are min / median / max over pairs in each set (M0 baseline is a single pair; units are percent).

| Metric | M0 baseline (1 pair) | M5 baseline (21 pairs) | Cross-mode (15 pairs ADU, 8 pairs e-) |
|---|---|---|---|
| **ADU tile-step rms** | 0.009 | 0.013 / 0.024 / 0.040 | **0.635 / 0.656 / 0.670** |
| ADU tile-step max | 0.020 | 0.029 / 0.058 / 0.099 | 1.25 / 1.33 / 1.34 |
| **e- tile-step rms** (robo43 products) | 0.009 (shared gain set) | 0.93 / 1.40 / 1.92 (independent PTC) | 0.90 / 1.14 / 1.66 |
| e- tile-step max | 0.020 | 2.0 / 3.2 / 4.9 | 2.0 / 2.3 / 5.5 |
| Tile-step rms after own continuity renormalisation | 0.028 | 0.021 / 0.054 / 0.117 | 0.042 / 0.064 / 0.118 |
| Null (pseudo-boundary) rms, ADU | 0.011 | 0.007 / 0.011 / 0.015 | 0.032 / 0.039 / 0.047 |
| Per-tile median of ratio, rms over 16 tiles (ADU) | 0.52 | 0.11 / 0.31 / 0.77 | 1.71 / 1.94 / 2.60 |
| Large-scale p2p, full smooth map (ADU) | 2.5 | 0.64 / 1.63 / 3.73 | 8.3 / 9.3 / 12.3 |
| Large-scale p2p within tile, median over tiles (ADU) | 1.03 | 0.28 / 0.68 / 1.78 | 4.5 / 5.2 / 6.6 |
| Pixel-scale rms observed | 0.362 | 0.343 / 0.409 / 0.477 | 0.303 / 0.431 / 0.517 |
| Pixel-scale rms expected (Poisson) | 0.351 | 0.331 / 0.372 / 0.450 | 0.215 / 0.356 / 0.446 |
| **Pixel-scale excess rms** | 0.088 | 0.090 / 0.137 / 0.192 | 0.214 / 0.246 / 0.281 |
| obs / exp | 1.03 | 1.03 / 1.06 / 1.13 | 1.16 / 1.22 / 1.41 |

Principal cross pair (M0_all / M5_pool, ADU), per-tile median of the ratio in % (rows = tile rows 0 and 1, columns 0-7):
- row 0: 5.74 3.62 3.69 1.91 1.41 1.69 2.29 4.50
- row 1: 4.54 1.95 0.05 -0.63 -0.43 -0.76 0.68 1.61
- This is dominated by a smooth G/R gradient, not by steps.

### 4.1 Single masters (tile-step rms, %, vs the continuity-corrected)

| Master | n flats | ADU step rms | e- step rms | e- step max |
|---|---|---|---|---|
| M0_0605 | 4 | 1.65 | 1.65 (ADU, no gain) | 4.15 |
| M0_0620 | 6 | 1.65 | 1.10 | 2.58 |
| M0_all | 10 | 1.65 | 1.09 | 2.57 |
| M5_20251027 | 8 | 1.99 | 1.28 | 2.85 |
| M5_20251111 | 6 | 1.99 | 1.45 | 3.73 |
| M5_20251121 | 5 | 1.99 | 1.46 | 3.68 |
| M5_20251202 | 10 | 2.01 | 1.03 | 2.00 |
| M5_20251217 | 7 | 2.00 | 1.06 | 2.57 |
| M5_20251224 | 8 | 2.00 | 0.86 | 1.81 |
| M5_20260104 | 8 | 2.01 | 0.64 | 1.53 |
| M5_pool | 33 | 2.00 | 0.76 | 1.81 |

- Raw ADU steps are 1.7-2.0 % rms (true amplifier gains differ by about +/-3 % tile to tile).
- PTC conversion removes only part of this. Every e- master keeps 0.6-1.5 % rms steps (max 4 %).

### 4.2 Tile factors and gain errors

- **Continuity factor stability (ADU flats):**
  - Std across the 7 M5 masters (Oct 2025-Jan 2026) is 0.014-0.039 % per tile.
  - M0 20250605 vs 20250620 differ by 0.002-0.033 % per tile.
  - So the pattern is a stable property of the mode.
- **Cross-mode correction rho_t (%, tile index = row*8 + col, ratio M0/M5 per tile = exp(+rho)):**

| Tile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| rho (%) row 0 | -0.49 | -0.35 | +0.88 | -0.10 | -0.24 | +0.06 | -0.40 | -0.50 |
| rho (%) row 1 | -0.41 | -0.17 | -0.31 | +0.04 | +0.66 | +0.33 | +0.93 | +0.06 |

  rho has rms 0.46 % and max 0.93 %. To make a Mode 0 ADU flat usable on Mode 5 data, multiply its tile t by exp(-rho_t). Checked against the measured boundary steps of the M0_all / M5_pool pair: the boundary 0->1 predicts +0.14 % vs 0.13 % measured, and 1->2 predicts +1.23 % vs 1.33 % measured.
- **Leave-one-out transfer error** (rho from the other masters, applied to the held-out pair): 0.026 % mean, 0.044 % max (rms over tiles).
- **PTC gain error** (PTC gain / continuity gain, per tile): 0.5-1.1 % rms per master (M0_0620 0.80; M5 0.78, 1.08, 1.02, 0.92, 0.71, 0.57, 0.48; M5_pool 0.58). Across the 7 M5 nights the mean error pattern has rms 0.53 %, the night-to-night scatter 0.68 %, and the mean inter-night correlation of the error pattern is 0.33. So the PTC error is about half random, half reproducible.
- **PTC gain ratio pattern** between modes (M5 mean / M0) has rms 1.04 %, versus the true pattern difference rho of 0.46 %. Converting to electrons with PTC gains therefore makes the cross-mode step worse (median 1.14 %) than leaving the flats in ADU (0.66 %).

## 5. Verdict (numeric thresholds)

Proposed acceptance criteria for treating two flats as interchangeable:
1. Tile-boundary step rms (gain-independent ADU flats, or e- flats made with the same gain set) <= 0.06 % (1.5x the worst same-mode baseline of 0.040 %) and always <= 0.2 %.
2. Max single step <= 0.2 %.
3. Pixel-scale excess rms <= 0.19 % (worst same-mode baseline).
4. Within-tile large-scale p2p <= 1.8 % (worst same-mode baseline).

| Criterion | Cross-mode (as-is) | Result |
|---|---|---|
| 1 ADU step rms 0.06 % / 0.2 % | 0.64-0.67 % | **FAIL** (10-17x the threshold, 16-70x the baseline) |
| 1 e- step rms 0.2 % | 0.90-1.66 % | **FAIL**, but the same-mode independent-gain baseline also fails (0.93-1.92 %) |
| 2 max step 0.2 % | 1.25-1.34 % (ADU), up to 5.5 % (e-) | **FAIL** |
| 3 pixel excess 0.19 % | 0.21-0.28 % | marginal fail, **not attributable** to mode (G vs R, see limits) |
| 4 within-tile large-scale 1.8 % | 4.5-6.6 % | fail, **not attributable** to mode (G vs R) |
| 1 after per-tile continuity renormalisation | 0.042-0.118 % (own factors); 0.026-0.044 % transfer error | **PASS** |

**Verdict:** incompatible as-is on the filter-independent metric. Compatible after a per-tile continuity renormalisation. Not testable for large-scale and pixel-scale structure with the available data.

## 6. Recommendation for robo43

1. **Never allow a cross-mode flat as-is.** Tile steps of 0.65 % (ADU) or about 1.1 % (e-) exceed the 0.2 % requirement. Flats should stay per readout mode, as the pipeline already groups them.
2. **Fallback only with a per-tile renormalisation, and only for the same filter.**
   - Estimate per-tile continuity factors from the boundary strips of any master flat of the mode (a few lines; 0.03 % noise).
   - Fold them into the mode's per-tile gain table. The correction must be applied to the gains, so that flat and science stay on the same tile scale. Renormalising only the flat would leave the science steps uncancelled.
   - With this, the cross-mode residual is 0.03-0.12 %.
   - A mode that has no flats of its own cannot derive its own factors. The mode-specific table is stable to 0.02-0.04 % over 3 months, so it can be tabulated once per mode.
   - Not tested: whether a table derived for G transfers to other filters (it should, since tile steps are amplifier effects), because only G and R exist.
3. **Not as a count-based fallback (fewer than N flats) without 2.** Even an N-flat Mode 0 flat has 1.1 % steps against Mode 5 science.
4. **Related finding for in-mode flat reuse (not verified on science frames).** Steps cancel in-mode only because flat and science share the same gain set. The baseline of two same-mode masters with independent PTC gains is 0.93-1.92 % rms. A reused older master flat (`install_master_flat`) combined with gains freshly measured from a short pool would give the same size of steps. This should be checked on a reduced frame.
5. **Improving the gain table in general** (continuity-corrected per-tile gains) would remove the 0.5-1.1 % PTC error per measurement, and the single-flat-pair M0 measurement and the failed 20250605 measurement, as a side effect.

## 7. Limitations

- **No shared filter.** The cross-mode ratio is G (Mode 0) / R (Mode 5). Tile steps are filter-independent (an amplifier boundary cannot be created by a filter), so the verdict on steps stands. The within-tile large-scale (4.5-6.6 % vs 0.3-1.8 %) and pixel-scale excess (0.21-0.28 % vs 0.09-0.19 %) differences are confounded with filter colour and could not be separated from a mode effect. No same-mode two-filter control exists to estimate the colour term.
- **Flat level.** Mode 0 flats are at 33 000 e- (about 16 000 ADU) and Mode 5 at 15 000-24 000 e-. A non-linearity difference between modes cannot be separated from the gain-pattern difference.
- **Mode 0 coverage is thin.** Two nights only (4 and 6 usable flats). Only one night gives a PTC gain, from one flat pair per tile. The M0 e- baseline is therefore a shared-gain-set case (0.009 %), not an independent-gain one.
- **Sky flats, not dome.** Twilight gradients differ per night. They enter the per-tile median and large-scale baselines (up to 1.8 % within a tile) but not the gradient-corrected steps.
- **Pixel-scale expectation** is Poisson only. Observed/expected is 1.03-1.13 in the baselines, so the expectation is adequate but not exact.
- **Tile geometry.** 1152 x 4616 is read from the step profile and the robo43 geometry, not from a header per frame.
- **No science frames** were flat-fielded; the photometric effect of the steps is inferred, not measured.
- The first Mode 0 build used `--config` before the subcommand and was discarded (the level cut then used the default 0.2); all reported masters use `[calib] flat_min_level_frac = 0.15` after `reduce`.
