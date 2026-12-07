# Gaia proper-motion propagation: re-match of all loaded nights (2026-12-04)

User 2026-12-04: "add the proper-motion propagation to the Gaia matching", then "commit and merge, then rerun all nights".

## Code (main, not pushed)
- 70fc7bc (merge e36ef78): `catalogs.compute_neighbour_dilution` propagates every Gaia DR3 position from
  `search.gaia_ref_epoch_jyear` (2016.0) to the night's mean frame epoch before the star -> Gaia match (2.0") and the
  Gaia -> nearest-other match (8"). The Gaia fetch includes pmRA/pmDE; cache tag `gaia_dr3_pm_*` (the 58 old
  `gaia_neighbours_*` files, 6.0 GB in ~/.cache/relphot/search, are no longer read). The Gaia box query uses `cache=False`
  (astroquery had cached an empty CfA-mirror reply). `load-night` / `reload-search` overwrite a differing
  `object.gaia_id` / `neighbour_sep_arcsec`; a NULL never clears one. Trigger and live check: tests/reports/TIC065144290_20211016_REPORT.md.

## Run (unit gaiapm-rerun-20261204, 13:28-21:52)
Script /mnt/sto01/T80S/reduced/run_gaiapm_research.sh, log /mnt/sto01/T80S/reduced/run_gaiapm_20261204_1328.log. Backups
relphot_20261204_1427.dump (before) and relphot_20261204_2136.dump (after). Old search outputs are in
<night>/relphot/lc/pre_gaiapm_20261204/.
1. Prefetch: one Gaia+pm cone per field, the superset of every cone the field's nights had asked for (old cache keys). MC0087:
   (79.4676, -70.8737) r 1.2087 deg, 2,554,312 sources (2,017,727 with pm), 999 s. 20211015 field: 3,632,367 sources
   (2,321,974 with pm), 2,230 s. S-PLUS field: 15,087, 221 s. WASP-4 / WASP-145 fields: 2,006 / 5,024, 34 s each. The night-45 field was cached by the live check.
   Each night's search then cut its cone from the cache (44 of 45 logs say so; night 45 used its own cached cone).
2. `relphot search` for night_id 1-45, 3 in parallel (15-2,221 s per night, median 853 s). Each night was checked for the
   propagation log line, no "cross-match failed", a Gaia-id fraction no lower than before and known variables >= 95 % of before.
   No night failed.
3. `relphot db reload-search` x45, 4. `relphot db analyze --all --keep-vetted`.
Nights 46 (20250407) and 48 (20250418) were loaded during the run with the new code. They are not part of the re-match but are
in the "after" DB counts.

## Results
- **Transit candidate sets identical on all 45 nights** (star ids, candidate flags, centre times); known-variable counts identical
  on every night.
- Search metrics, all 45 nights (5,664,324 star-night rows): 28,179 Gaia ids changed (0.50 %), 860 gained, 749 lost.
  The ROBO43 and S-PLUS nights changed 0-3 ids each; the crowded LMC field MC0087 changed ~0.5 % per night (297-774).
- What the changes are (20260104, 684 changed ids, positions at the night epoch J2026.012): the old and new Gaia source are almost
  equally far from the measured position (median |d_old - d_new| 0.017", 90 % < 0.049"). They are typically 1.56" apart, with the
  measured position ~0.93" from each. These are unresolved pairs whose id flips on a shift of a few hundredths of an arcsecond. 24 of
  the 684 new matches have pm > 20 mas/yr; for those the propagation corrects the match (as for TIC065144290 on night 45).
- DB objects (326,073 present before): gaia_id changed on 9,937 (3.0 %; an object is overwritten by each night that reloads it, so
  near-tie flips add up), gained on 13, cleared on 0. neighbour_sep_arcsec changed on 298,575, median by 0.009" (99 % < 0.21",
  6,514 by > 0.1"); 42 gained a separation.
- DB events on nights 1-45 after analyze vs before: NEIGHBOUR_BLEND events 2,610 -> 2,609, "known variable" auto-rejections 283 -> 283,
  search transits 4,001 -> 4,001, open transits 44 -> 44, variable detections 3,431 -> 3,431.
- Every vetted detection (3,598), its transit shape (3,090) and every user_night_review row (3,293) is byte-identical before and after
  (md5 fingerprints).

So the change mainly fixes high-pm stars that sat next to another Gaia source. For the rest it only reshuffles ids within unresolved
pairs, and it changes no verdict.

## Follow-ups
- The 58 old `gaia_neighbours_*` cache files (6.0 GB) can be deleted.
- Temp data: snapshots /ssdsto1/data/mnt/gaiapm_20261204_1328 removed after this report.
