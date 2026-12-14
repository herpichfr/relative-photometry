# ROBO43 at T80S cadence: what 90 s + 30 s sampling does to the two known transits (2026-10-17)

Plan: `PLAN_CADENCE_TEST.md`. Scripts: `scripts/cadence/` (merged into main 2026-10-19). Staging
`/ssdsto1/data/tmp/test_cadence/` was deleted on 2026-10-19; `scripts/cadence/run_all.sh` rebuilds it. Scratch DBs (kept):
`relphot_cadence_ref`, `relphot_cadence_c90`. Figures, metrics CSVs and block lists: `tests/reports/cadence_test/`. The
run logs sit next to them but are not in git (`*.log` is ignored).

## Method

- **Synthetic frames.** The ROBO43 per-frame forced-PSF photometry (`relphot/night.npz`, 30 s frames, 31.7 s spacing) was
  re-binned on the raw-frame grid in blocks of 4:
  - frames 1–3 are combined (flux summed, errors added in quadrature, flags OR-ed, mean time/FWHM/sky/position);
  - frame 4 is skipped;
  - the result is 90 s of exposure every 126.8 s, close to T80S's 90 s + ~30 s.
- **Drop rule.** A block is dropped if any member is missing (VALID=False or no raw file), was a PSF frame_fail, or was cut
  by production's frame-quality step. relphot then applied its own frame-quality cut to the synthetic night.
- **Downstream analysis.** The unchanged production chain ran on the synthetic nights: `reference --aper 0` →
  `lightcurves` → `clip_lc 4.0 15` → `search --snr-threshold 5.5` → `db load-night` → `db analyze --all`. The epoch-count
  constants were left unchanged, because they are what T80S runs with at ~130 s.
- **Baseline ("ref").** The same builder with blocks of 1, loaded into its own scratch DB. Validation passed on both nights:
  - the rerun reproduces production exactly (17/17 checks per night; night 4: 511/572 frames, 121 stars, 53 transits);
  - the forced WASP-145 b refit reproduces production det 71160 to all digits.

  "ref" is therefore production without the person vetting.

| | 0909 (WASP-4 b, V) | 0911 (WASP-145 A b, R) |
|---|---|---|
| Production frames kept | 511 / 572 | 316 / 351 |
| Synthetic blocks kept | 118 / 148 (drops: 44 quality-cut members, 9 VALID=False, 3+1 missing/1 s, 2 frame_fail) | 75 / 88 (27 quality-cut members) |
| relphot re-cut on synthetic | 0 | 4 → 71 kept |
| Stars stored ref → c90 | 121 → 159 | 404 → 585 |

## The two known transits

| | WASP-4 b, ref (=prod) | WASP-4 b, c90 | WASP-145 A b, ref (=prod) | WASP-145 A b, c90 |
|---|---|---|---|---|
| Points / in literature window | 459 / 181 | 92 / 39 | 300 / 101 | 70 / 24 |
| Points within ±15 min of ingress / egress | 32 / 49 | **4** / 10 | 55 / 50 | 15 / 11 |
| Search | SNR 11.9, tier 1, OK | SNR **9.4**, tier 2, SHARED_EPOCH | SNR 8.7, tier 1, NEIGHBOUR_BLEND | **not detected**: SNR 5.28 < 5.5, R90 fail |
| Search depth / duration | 3.13 % / 1.15 h | 3.60 % / 1.30 h | 0.73 % / 0.55 h | (0.70 % / 0.70 h, below threshold) |
| Shape fit (analyze) | depth 3.23 ± 0.27 %, T14 1.58 ± 0.13 h, tc +7.7 min vs lit. | depth 3.40 ± 0.35 %, T14 ≥ 1.52 h (**lower limit, "gap covers ingress"**), tc +6.5 min | search fit only: lower limit (gap covers egress) | — |
| Forced refit at the production guess (tc 2460930.64353, w 0.801 h) | — | — | depth 0.974 ± 0.096 %, T14 0.887 ± 0.085 h, ingress 0.37, χ²r 1.09 (= det 71160) | converges, but depth 1.37 % ± 4300, T14 1.18 ± 0.13 h, ingress 0.50, χ²r 1.62: **degenerate V-shape, depth unconstrained** |

Literature: WASP-4 b T14 2.16 h, depth ~2.4 %; WASP-145 A b T14 0.98 h, depth 1.16 %.

- **WASP-4 b (deep, 3 %, long) survives the cadence change,** at SNR 9.4 instead of 11.9.
  - The block-drop rule loses most of ingress: production frame-quality cuts sit there, and each one removes a whole block.
  - The fit can therefore only give a lower limit on T14.
  - Depth and tc are as good as in production: tc error 1.7 min vs 2.5 min.
- **WASP-145 A b (0.98 %, 0.9 h) is lost at T80S cadence.**
  - The dip is obvious by eye in the c90 light curve (figure `20250911_known_exop_WASP_145_A_b.png`), and the search
    scores it SNR 5.28, just under the 5.5 threshold, with R90 failing.
  - With 15/11 points across ingress/egress, even a forced fit cannot separate depth from ingress duration.
  - A ~1 % transit lasting ~1 h on a 13th-magnitude-equivalent star is therefore at the edge of what T80S-like sampling
    detects on a ~3 h night.

## Precision: sampling is not the limit, correlated noise is

- **Point-to-point scatter.** Per-star rms drops by a factor 0.57–0.62 for the faint, photon-limited stars, close to the
  white-noise expectation of 1/√3 = 0.577.
- **Bright stars.** They improve less: the ratio is 0.68–0.80 for the brightest 2 mag.
- **30-min binned rms.** White noise predicts it would get worse by √(4/3) = 1.15 at c90, since a 30-min bin holds 25 % less
  exposure. Instead it is essentially unchanged (median ratio 0.8–1.1 per magnitude bin, 0.93 for the brightest comparison
  stars; `precision_summary.csv`, columns `median_rms30_*`). On 30-min scales, which are the scales that matter for a
  transit search, the noise is correlated noise, not photon noise, so dropping a quarter of the exposure costs nothing there.
- **Error inflation.** The excess factor rises for the brightest bin (0911: 2.07 → 3.48), consistent with the same
  correlated noise now being a larger fraction of the per-point error.
- **Consequence.** Losing 75 % of the points costs less SNR than √4 would suggest for deep events (WASP-4 b: −21 %). For
  shallow events it costs the threshold margin, because the fixed epoch-count requirements apply at a 4× longer time scale:
  - search `min_in_transit_points` 5;
  - `step_min_side_points` 10;
  - clip window 15 epochs, i.e. 32 min instead of 8.

## Candidates and false events

| | 0909 ref | 0909 c90 | 0911 ref | 0911 c90 |
|---|---|---|---|---|
| Search transit events | 53 | 12 | 5 | 2 |
| Auto-rejected | 17 (coincidence 12, PSF systematic 7) | 1 (data gap) | 0 | 0 |
| New c90 events without a production counterpart | — | **0** | — | **0** |
| Person-rejected production events still detected | 38 / 38 | **5 / 38** | 4 / 4 | 2 / 4 |

- **The 90 s cadence created no new events on either night.** Every c90 detection is a production event, and 33 of the 38
  person-rejected false events on 0909 vanished.
- **Open candidates (night 4).**
  - det 39 (obj 2458, 4.8 %, 1.3 h) survives at SNR 9.7, tier 1.
  - det 41 (obj 2461) survives only at SNR 5.56, flagged SHARED_EPOCH | R90_SYSTEMATICS.
  - Dets 26 and 42 are gone.
  - The split eclipsing binary (dets 49/50) stays, flagged ON_VARIABLE. One half is auto-rejected for a data gap, the other
    fails R90.
- **Night 5.** The only two c90 events are the two false events you rejected (det 83 obj 2698, SNR 10.2, R90 fail; det 85
  obj 2797 ON_VARIABLE). The real planet is below threshold. So on this night T80S-like sampling would have shown one
  rejected-type false event at tier 1 and missed the planet.
- **Pile-ups.** The coincidence ("too many similar events") rule fired 12× in ref and 0× in c90. With fewer points, the
  systematics that make look-alike events on 0909 no longer reach threshold in many stars at once.

## Benchmark against the T80S MC0087 nights (production, 26 nights)

`metrics/benchmark_nights.csv`, `metrics/benchmark_shortest_t14.csv`.

- **Cadence.** T80S nights run at 130.7–131.5 s. The synthetic ROBO43 nights run at 126.8 s, so the epoch-based constants
  are exercised the same way.
- **Shortest durations.** The shortest SNR ≥ 7 durations on T80S are often 0.40–0.55 h. No real event that short survived in
  the synthetic nights; the c90 minimum is 0.70 h, while the 30 s data show 0.55–0.70 h. At ~130 s a 0.4 h box holds about
  11 points. **T80S events shorter than ~0.6 h deserve extra scepticism:** at that sampling they are most often produced by
  correlated noise or few-point outliers.
- **Detection limit.** The WASP-145 b result gives a concrete limit for the T80S analysis. A ~1 % / ~1 h transit needs
  roughly SNR 5.5 at 15–25 in-transit points. On T80S nights of < 1.5 h (1112, 1118, 1130, 1227), such events will
  usually be partial and fall below threshold.
- **Not comparable.** The event rates per 1000 stars per hour are not comparable (ROBO43: 257/652 stars in a small field;
  T80S: 70–190k).

## Caveats

- 3 × 30 s summed is not a real 90 s exposure. It carries 3× the read noise and the same scintillation per unit time, and
  the 30 s frames' guiding drift is averaged.
- The drop rule inherits production's frame-quality cuts at block level. On 0909 these cluster around ingress, so the
  WASP-4 b result partly reflects that night's conditions rather than the cadence alone.
- The literature WASP-4 b depth (2.43 %) in the figures is approximate. The WASP-145 A b tc is derived from the O−C in
  HANDOFF.md.

## Files

- `figures/`: 21 web-style two-panel light curves (ref | c90), plus `index.html`. Each shows points, a 10-point floating
  median, a 21-min median and the trapezoid fit, or a dotted tc for lower limits.
- `metrics/`: known-transit table, precision per star and per magnitude bin, detection lists with cross-match,
  auto-reject counts, person-rejected fate, T80S benchmark.
- `blocks_<night>.csv`: block membership and drop reasons. `run_all.log`, `VALIDATE.log`, `SETUPDB.log`.
