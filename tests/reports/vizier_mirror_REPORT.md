# VizieR outage: CfA mirror fix and catalogue re-match of T80S nights 36-43 (2026-11-27)

## Problem
Since 2026-11-23 the CDS VizieR main server (vizier.cds.unistra.fr) answers HTTP 404 on every /viz-bin/* endpoint. relphot's catalogue cross-match logs only a warning on failure, so the eight T80S nights loaded since then (night_id 36-43: 20260103-20260109 and 20260119) got `catalog_matches=0`: no known-variable or known-planet matches, no Gaia ids and no Gaia neighbour-dilution flags. Nights up to 20260102, and 20260117, had ~2,550-2,950 matches each. `catalog_match` is keyed per object, so only the 6,140 objects first seen on nights 36-43 were affected. The NASA exoplanet archive TOI query fails separately (ORA-00904 'HTM20') and has never worked; it was left out of this fix.

## Code (main, not pushed)
- 70aeac0: `VariableSettings.vizier_server` (default vizier.cfa.harvard.edu) and `vizier_timeout_s` (300 s) passed to every `Vizier(...)`. The Gaia neighbour cone (~1.1 deg, ~2 M rows) is fetched in 0.3 deg boxes with retries, because the mirror cuts off a full cone after ~60 s. `relphot db reload-search` now upserts `catalog_match` and fills `object.gaia_id` / `neighbour_sep_arcsec` the way load-night does.
- f6fadfd: boxes are padded by 0.01 deg and retried 5 times with a 30 s back-off.
- c091807: a cached Gaia cone that contains the requested one is cut instead of querying VizieR. An empty box reply is retried like an error. An interior box below 10 % of the median interior box is re-queried, and if it stays short the fetch raises, so nothing is cached.
- Tests: full suite 1002 passed.

## Live checks of the mirror (scratch, removed)
- Unpadded boxes, one field (79.4648, -70.9204, r 1.0478) against the pre-outage CDS cache of the same cone: 1,770,292 vs 1,773,516 sources in 2,152 s, with 3 retries (504 / ChunkedEncodingError). The 3,314 missing sources with a G magnitude all lie within ~0.001 deg of the RA edges between neighbouring boxes, so VizieR boxes leave ~1" gaps. With 0.01 deg padding the two worst boxes miss 0 of 157,686 sources (409 without padding).
- First re-run (unit catfix-t80s-20261127, stopped 19:06): for 20260106 the mirror returned HTTP 200 with 13 of 60 boxes empty and ~12 cut to ~1,100-1,300 rows (~20,000 expected). Only 638,468 rows were cached instead of ~2.0 M, and 40 % of stars got a Gaia id. The run's sanity check (Gaia id fraction > 0.5) stopped it before any DB step. The damaged cache was moved out of the cache dir.
- Mirror caches for 20260103 and 20260104, compared with pre-outage CDS caches cut to the same cones: 2,016,909 vs 2,016,920 and 2,198,487 vs 2,198,627 sources (64 and 140 missing, at the cone edge). Complete.
- The mirror's known-variable catalogues (B/vsx, I/358 vclassre, II/366 catv2021) scale with cone area like the October CDS files (VSX 12.5-14.1 k rows). Complete.

## Re-run (unit catfix-t80s-20261127b, 19:14-22:04)
Script /mnt/sto01/T80S/reduced/run_catfix_t80s_research.sh, log /mnt/sto01/T80S/reduced/run_catfix_20261127_1914.log. Backups relphot_20261127_1914.dump (before) and relphot_20261127_2149.dump (after). Old search outputs are in <night>/relphot/lc/pre_catfix_20261127/.
Six nights cut their Gaia neighbours from cached CDS cones (cross-match 12-31 s). 20260109 and 20260119 were not covered by any cached cone and came from the mirror (3,902 s and 2,716 s, no retries needed).

| night | id | known var. | Gaia id / stars | candidates | catalog_rows | gaia_rows |
|---|---|---|---|---|---|---|
| 20260103 | 36 | 2,718 | 85,439 / 85,940 | same | 2,550 | 71,129 |
| 20260104 | 37 | 2,937 | 121,681 / 122,127 | same | 2,652 | 94,262 |
| 20260105 | 38 | 3,053 | 140,814 / 141,254 | same | 2,749 | 119,431 |
| 20260106 | 39 | 3,323 | 175,719 / 176,083 | same | 2,856 | 142,910 |
| 20260107 | 40 | 2,954 | 123,324 / 123,662 | same | 2,637 | 98,482 |
| 20260108 | 41 | 3,135 | 151,310 / 151,959 | same | 2,811 | 126,884 |
| 20260109 | 42 | 3,536 | 195,631 / 196,137 | same | 3,232 | 172,598 |
| 20260119 | 43 | 3,175 | 151,482 / 152,635 | same | 2,947 | 134,758 |

"same" = transit candidate set identical to the original search (star ids, flags, centre times).

DB, nights 36-43, before -> after: objects first seen on these nights with a catalog_match row 0 -> 106; without a Gaia id 6,140 -> 19; with a neighbour separation 0 -> 6,110; NEIGHBOUR_BLEND events 0 -> 277; catalog_match rows overall 4,962 -> 5,082. Transit verdicts did not change: open transits 109 -> 109 and "known variable (T80S)" reasons 126 -> 126 (252 DB-wide, unchanged). Every vetted detection (3,402), its transit shape (2,899) and every user_night_review row (3,101) is byte-identical before and after (md5 fingerprints). So in practice the outage cost metadata (Gaia ids, neighbour-blend flags, catalogue labels on new objects), not verdicts.

## Follow-ups
- The multinight run mn_run 20 needs nothing: multinight, multisearch and load-multinight use no catalogue matches. Re-running multisearch would only refresh informational cross-reference columns.
- TOI: `NasaExoplanetArchive.query_region(table="toi")` fails (ORA-00904); `query_criteria` with an ra/dec box works. Not fixed, so all nights stay consistent (TOI was never matched).
- Future VizieR failures still produce only a warning in `relphot search`. A night's `catalog_matches=0` in load_night.log is the sign to look for.
