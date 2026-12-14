# TOI query fix and empty-cache fix: catalogue re-match of all loaded nights (2026-12-10/11)

User 2026-12-10: "do 1-4" (3: durable VizieR cache fix, 4: TOI query fix), then "yes" to re-running the TOI catalogue match
for every other processed night.

## Code (main, not pushed)
- a93c75b (merge 3f7db26): `catalogs._cached` and `variables.fetch_known_variables` never write an empty table and treat a
  header-only ECSV as a cache miss; the VizieR variable queries use `cache=False` and log a WARNING on 0 rows (an outage on
  2026-12-10 had cached empty replies in both the astroquery pickles and relphot's ECSVs, see
  tests/reports/TIC269071459_20250504_20250505_REPORT.md). The TOI table is queried with
  `NasaExoplanetArchive.query_criteria(table="toi", select="toi,pl_orbper,pl_trandep,ra,dec")` over a dec/RA box (exact RA
  half-width asin(sin r / cos dec), RA wrap, pole) and cut to the cone; the old `query_region` on table `toi` failed on every
  night ("exoplanet archive table toi unavailable"), so until this run the DB had no TOI `catalog_match` row except the one
  written for night 64 the same day.

## Run
- Nights 64 (20250504) and 66 (20250505): /mnt/sto01/T80S/reduced/toifix_20261210.sh NIGHT (unit t80s-toifix-0504-0505,
  2026-12-10 17:18-17:20): both found TOI-4259.01 (obj 373790). Logs /ssdsto1/data/T80S_reduced/psf_rerun_logs/<night>.toifix.log.
- The other 56 loaded nights (54 T80S, 2 ROBO43; night_id 1-63, 65): /mnt/sto01/T80S/reduced/run_toi_research.sh
  (unit relphot-toi-rematch, 2026-12-10 19:54 - 2026-12-11 03:48; adapted from run_gaiapm_research.sh, same search arguments
  as scripts/psf/psf_night.sh), log /mnt/sto01/T80S/reduced/run_toi_20261210_1954.log. Backups relphot_20261210_1955.dump
  (before) and relphot_20261211_0333.dump (after). Old search outputs in <night>/relphot/lc/pre_toifix_20261210/.
  1. `relphot search` per night, 3 in parallel (18-3,193 s, median 808 s). Each night was checked for no "cross-match failed",
     no "exoplanet archive table ... unavailable", a Gaia-id fraction no lower than before and known variables >= 95 % of before.
     No night failed.
  2. `relphot db reload-search` x56, 3. `relphot db analyze --all --keep-vetted`.
- Night 68 (20250506) was loaded during the run with the new code (its TOI query worked; no TOI in that field). It is in the
  "after" counts below.

## Results
- **Transit candidate sets identical on all 56 nights** (star ids, candidate flags, centre times); known-variable counts
  identical on every night; Gaia-id fractions identical.
- **Vetted rows unchanged**: vetted detections (3,742), their transit shapes (3,228) and user night reviews (3,436) are
  byte-identical before and after (md5 per row).
- DB counts before -> after analyze: TOI rows 1 -> 3, NASA Exoplanet Archive rows 3 -> 3, variable-catalogue rows 688 -> 688,
  known-variable auto verdicts 290 -> 290, search transits 4,142 -> 4,143, open transits 37 -> 38, variable detections
  3,567 -> 3,578 (the +1 transit and +11 variables are night 68).
- New `catalog_match` rows: obj 336853 = TOI-4234.01 (TIC745450031 field, nights 46/48/52/54) and obj 351326 = TOI-4357.01
  (TIC300013123 field, nights 50/51/57/58); with night 64's obj 373790 = TOI-4259.01 that makes 3 TOI rows.

### TOIs found by the search but with no stored object
A `catalog_match` row needs a stored object (a star with a `star_night` row); reload-search skips stars that did not pass the
light-curve cut. These hosts have no stored light curve (rms NaN in the search metrics), so no row was written:

| Field / nights | Name | Search matches | Why no row |
|---|---|---|---|
| MC0087, all 39 nights | TOI-2248.01 | 2 stars per night (1 on 20251231) | neither star stored on any night |
| WASP-4 (ROBO43 20250909) | TOI-232.01 | 1 star (star 133) | not stored; WASP-4 b itself is on obj 2484/2485 (NASA Exoplanet Archive) |
| TIC065144290 (20211016, night 45) | TOI-626.01, GJ 2056 b | 2 stars + 1 star | not stored (the TOI-626.01 star is very bright, instrumental mag -14.0) |

Not checked: why the TOI-2248.01 stars fail the cut on every MC0087 night (saturation or a quality flag); whether
TOI-232.01 is WASP-4 b itself matched to a third (unstored) source.

## Temp data
- Before/after snapshots in /ssdsto1/data/mnt/toi_20261210_1954 (788 kB) removed after this report.
