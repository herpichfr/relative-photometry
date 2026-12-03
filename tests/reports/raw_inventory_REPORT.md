# Raw-data inventory: first live load (2026-12-03)

Branch `raw-inventory`. Schema v17 (`017_raw_data.sql`): `raw_frame`, `raw_header`, `raw_rule`, `raw_scan_dir`,
view `raw_night_summary`, nullable `relphot.frame.raw_id`. Archives: T80S and ROBO43 only (user: bc060 and
`/mnt/sto01/robo43` stay out until reorganised).

## Steps
- Backup before migration: `/ssdsto1/data/relphotDB/backups/relphot_20261203_1359.dump`.
- `relphot db init` -> applied migration 17.
- `relphot db scan-raw --archive T80S --archive ROBO43`: 50 s, 5518 files (T80S 4402 in 135 nights, ROBO43 1116 in
  2 nights); relphot.frame linked 3105/3105 (T80S 2182, ROBO43 923), 0 unlinked.
- Marker rules created automatically from `UNUSABLE.txt`: 20260110 (12 frames), 20260118 (39).
- Manual rules (user decisions):
  - `relphot db raw-rule add --archive T80S --night 20260119 --frame-type science --before 2026-01-20T03:00:00Z --reason block_skipped --note "..."` -> 12 frames.
  - `relphot db raw-rule add --archive T80S --object MC0092 --reason field_unusable --note "..."` -> 156 frames.
- Web image rebuilt, `relphotdb-web` and `relphotdb-worker` restarted (worker idle, queue empty).

## Status counts after the rules
| archive | used | dropped_relphot | dropped_astrometry | excluded | not_processed | calibration |
|---|---|---|---|---|---|---|
| T80S | 2062 | 121 | 29 | 219 | 508 | 1463 |
| ROBO43 | 827 | 98 | 0 | 0 | 20 | 171 |

## Checks against known cases
- 20251204: 40 MC0087 `used`, 27 MC0092 `excluded/field_unusable` (mixed raw dir).
- 20251202 / 20251203: 42 + 42 MC0092 `excluded/field_unusable`.
- 20251104 (night_id 6) also holds 45 MC0092 frames (00:30-02:08 UT, raw since 2026-10-02) that the pipeline
  never reduced; now `excluded/field_unusable`. The 45 MC0087 frames: 44 `used`, 1 `dropped_relphot`.
- 20260119: 25 `used`, 2 `dropped_relphot` (sky/scatter cut), 12 `excluded/block_skipped`.
- 20260110 / 20260118: all science frames `excluded/night_unusable`, bias stays `calibration`.
- T80S `not_processed` 508 = science frames of nights never reduced (20260120-20260301 etc.).

## Not verified
- The Raw data tab was not checked in a browser (API endpoints verified with curl on the live service).
