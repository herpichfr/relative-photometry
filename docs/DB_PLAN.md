# relphot results database — design (DB_PLAN)

Status: agreed with the user 2026-09-28. This file is the spec for `relphot db` (loader) and
`relphot.web` (query server). Build order at the end.

## Decisions

- PostgreSQL 17 + q3c, rootless podman, data in `/ssdsto1/data/relphotDB/pgdata`, published on
  `127.0.0.1:5433` only (the host already runs PostgreSQL on 5432 and MariaDB on 3306).
- Web server (FastAPI + Jinja2 + Plotly.js, vendored) in its own container on `127.0.0.1:8050`.
- Stars that fail the noise cut are NOT stored at all.
- Classification is two independent flags (schema v4), not one exclusive class. Binding rules:
  R1 a planet host is never rejected or downgraded because a new transit differs in depth or
  shape (multi-planet systems); R2 a star can be a variable AND a planet host, and neither the
  pipeline nor a manual edit makes the two exclusive; R3 periods are provisional -- never withheld
  for being imprecise; store uncertainty, provenance and history; R4 transit events are never
  merged automatically -- every pair of transit events of one object gets a "matching transits"
  probability from depth and eclipse shape; R5 known (literature) variables are re-analysed on the
  multi-night data and every re-observation (each new distinct set of nights) yields a
  period-verification record (observed period, literature period, difference, errors), history kept.
- CLASS rules (no manual pin; `relphot.objflags.refresh_flags`, run first by every refresh). User
  decisions are per night, never absolute: a person's verdict (CONFIRMED / REJECTED / NULL = auto, one for
  EXOP and one for VAR, in `user_night_review`) overrides only the automatic evidence of the night it is
  set on. `is_exop` = known planet match (catalog 'NASA Exoplanet Archive' or 'TOI') OR a multi-night
  'bls' detection in `db.class_multinight_kinds` OR at least one night that is "on" for EXOP. A night is
  on for EXOP when its verdict is CONFIRMED, or the verdict is NULL and the night has a search
  'transit'/'bls' detection whose status is not REJECTED (a REJECTED detection removes only that event) and
  that is not auto-rejected (see "Coincident events" below; a person's CONFIRMED overrides that).
  `is_var` likewise: known variable match (any other catalog) OR a multi-night
  'internight'/'ls_periodic'/'recurrent' detection in `db.class_multinight_kinds` (default: only
  'recurrent' -- 'bls'/'ls_periodic'/'internight' thresholds are uncalibrated and dominated by night-step
  artefacts) OR a night on for VAR ('variable'/'internight'/'ls_periodic'/'recurrent'). Literature and
  gated multi-night evidence always count and no night verdict removes them. A new night is always
  evaluated automatically, even for an object with verdicts on older nights (those apply only to their
  own nights). Detections a person created by reprocessing (`origin = 'user'`) never count. There is no
  precedence between the two flags. `exop_source` / `var_source` are 'manual' iff the object has a verdict
  of that kind on some night; `class` is only a derived label (EXOP+VAR if both, else EXOP / VAR / UNC),
  `class_source` is 'manual' iff either source is. `n_review_pending` counts the nights with an
  UNCONFIRMED search transit/variable event and no verdict for that flag, plus the UNCONFIRMED gated
  multi-night events (filter `needs_review`); `n_nights_reviewed` counts the nights with a verdict or note
  of the person's or a CONFIRMED/REJECTED event (filter `user_reviewed`). `object.status` / `notes` are
  informational and never change the class. Since the BLS PERIOD branch requires `is_exop`, gating 'bls'
  out of CLASS also removes it from the PERIOD 'BLS' source until `class_multinight_kinds` includes it.
- One verdict, two views (schema v15 for VAR). A night's EXOP verdict and the `status` of that object's
  ACTIVE (`superseded_by IS NULL`) per-night `transit` events on it are one value; so are its VAR verdict and the
  status of its per-night variability events (`objflags.NIGHT_VAR_KINDS`; only `variable` is stored per night, the
  other kinds belong to a multi-night run). Every write keeps them equal, in its own transaction: events -> night
  is CONFIRMED if any event is CONFIRMED, else REJECTED if all are REJECTED, else no verdict (`night_verdict`);
  night -> events is REJECTED rejects all, CONFIRMED confirms the not-rejected ones (all if all were rejected),
  clearing resets the events that carried the cleared verdict (`plan_night_to_events`). The writes are `PUT` of a
  night review, the `PATCH /api/object` shorthands, `PATCH /api/detection` (one event; for EXOP also the bulk
  `POST /api/detections/review` and "keep this") and the worker's RERUN event. A night with no event of the kind
  keeps its verdict on its own; the note is never mirrored. A night reload keeps the reviews and re-attaches the
  saved statuses; a night whose active events then no longer say its EXOP or VAR verdict (a new event no saved
  review reached) has them set to it as the web would (`load_night._align_night_events`).
  `migration 015` brought the stored rows into agreement, night -> events (what the person set).
  After a web write that changes a flag the object's class and period are re-derived at once
  (`objperiod.refresh_derived`: `refresh_flags` and `refresh_period`; the web cannot import `relphot.db`, which
  needs pandas, and its role may only write those columns), and a VAR verdict also sets `object.var_reviewed_at`.
  `relphot db analyze` (no `--all`) re-targets an object whose `var_reviewed_at` is newer than its oldest
  periodogram, so its LS + Fourier period estimate and the `VARIABILITY` check of its nights are redone once
  (the fit writes new periodograms; it is not retried until the verdict changes again or new data arrive).
  A night's VAR verdict REJECTED means that night's photometry is not reliable for variability, not that the
  star is not a variable: that night's light curve is left out of the object's combined periodogram, period
  estimates (`period_estimate.night_ids` lists the nights used; an older estimate fitted on it is skipped by the
  PERIOD choice and by the `VARIABILITY` rule's confirmed period), guided estimates (unless that single night is
  asked for) and the `VARIABILITY` fold, and its auto variability events are rejected; `is_var` and the other nights
  are untouched. CONFIRMED on any night makes the object a variable, fitted on all its other nights (core and
  loose). The web greys a rejected night on the combined and phase plots and leaves it out of the Fourier model;
  `PATCH is_var=true` confirms every night but those already rejected.
- The per-night search no longer drops a transit event because the star is also variable (or a known
  variable of a disqualifying type): the event stays a candidate and carries the informational
  `ON_VARIABLE` flag (it never changes the tier). TOO_DEEP events still route to variables.
- `object.status` and `detection.status` are only ever set by a person (the automatic cross-candidate verdict
  has its own column, `detection.auto_status`). A reload of a night keeps
  them: saved `status`/`notes` of the night's detections are re-attached to the new detection of the
  same object and kind (a transit only if its tc is within half its duration; any other kind by object
  and kind); what cannot be matched is logged and kept in `detection_review_orphan`. Objects a person
  touched (per-night review verdicts, period source, non-default status, notes) are never dropped as orphans
  (a reload of the same night reuses its night_id and keeps the verdicts intact).
- R6: a transit duration is reported for every event, but for an incomplete transit (flags EDGE or
  PARTIAL, a fit window truncated by the night's first/last epoch, or a gap longer than 2x the median
  cadence that contains the predicted ingress or egress -- a gap in the middle of the transit does not
  shorten it) it is only a minimum: it is stored with a lower-limit flag
  (`detection.duration_lower_limit`, `transit_shape.t14_lower_limit` + `incomplete_reason`,
  `object.duration_lower_limit`), compared one-sidedly, and shown as "≥ x.xx h", never as a measurement.
- Errors of blended / noisier-than-formal stars are inflated at the light-curve stage (schema v6), so the
  search, the multi-night tie and the database all use them. Per star and aperture
  `err_scale = max(1, sigma_p2p / median(lc_err))`, `sigma_p2p` = 1.4826 x MAD of the first differences of
  consecutive kept epochs / sqrt 2 (a transit's edges and any slow variability add a handful of differences
  at most, so it is transit-safe: no trend is fitted). `lightcurve.inflate_errors` chooses who gets it:
  `none`, `blended`, `excess` (default), `all`. "Blended" is data-defined (no catalogue exists at that stage):
  the SExtractor neighbour/blend FLAGS bits (1, 2) are set in >= `lightcurve.blend_min_frame_fraction`
  (0.05) of the star's kept frames. `excess` = blended stars plus any star whose measured factor is
  >= `lightcurve.err_scale_excess_min` (1.5): on ROBO43 20250911 the excess is a bright-star noise floor
  (WASP-145 A, star 516: point-to-point 6.6 ppt against a formal 1.8 ppt, factor 3.7; the unblended
  comparison stars of the same brightness show 3.4-3.8), which "blended" alone would not cover.
  `lc_err` in `*_lightcurves.parquet` is the inflated error (`lc_err_raw` keeps the formal one);
  `*_starstats.parquet` and `star_night` carry `err_scale` and `blended`; `expected_noise` stays the
  formal prediction (so the noise cut is unchanged) while `chi2_reduced` uses the inflated error.
- User-guided reprocessing (schema v6). Reprocessing is strictly on demand: only the web's RERUN submit inserts
  a request; reloads, analyze, edits and adopt never do. A person can queue a re-run of one object with their
  own guesses (`reprocess_request`, INSERT-only for the web role, `NOTIFY relphot_reprocess` by trigger); a
  host worker (`relphot db reprocess --watch`, owner role) works the queue off FIFO, one transaction per
  request, failures marked with their error text. A variable request is a period search in the windows
  `guess x h x (1 +/- db.guided_period_window_frac)`, h in (0.5, 1, 2) (default 0.2), refined by the Fourier
  fit and stored as a `period_estimate` with `method = 'LS-guided'` (the guess in `guess`; a later request on
  the same nights replaces it, the request history keeps every result); it never changes PERIOD -- the web's
  "Adopt as period" sets a manual period with the estimate's error. A variable request with night_id runs on
  that night alone (no tie); night_id NULL means all nights. A transit request is the D1 trapezoid
  fit started at the guessed centre/width; the result is a new `transit_shape` on a NEW detection with
  `origin = 'user'` (a search detection within half the width is linked in `extra`, never overwritten).
  User detections take part in the matching-transit table (never merged), are not deleted by a night reload
  (a reload replaces `origin = 'search'` only, and spares objects holding a user detection or a request), and
  never set `is_exop` or the best-transit summary.
- Long periods (schema v6): per-night-normalised flux and a free offset per night both absorb variability
  slower than a night. A period estimate whose chosen peak is longer than `db.long_period_days` (1 d) uses
  tie-calibrated magnitudes (a tie covering >= 2 of the object's nights defines the data, only those nights)
  and a Fourier fit with a single offset; without such a tie it is stored with
  `verify_status = 'long_period_needs_tie'`, no `period_err`, no verification and is never the object's
  PERIOD. The note says when the baseline covers < 2 cycles ("unconstrained beyond the lower bound"), and a
  literature-window peak on the LS grid's edge is not a resolved peak, so never `verified`. Every estimate stores
  `phase_coverage` (fraction of 20 phase bins with a point), `n_cycles` (baseline / period) and, for >= 2
  nights, `alias_periods` / `alias_powers` (the one-day aliases |f +/- 1 d^-1|, the two-day aliases and the
  next-highest LS peaks, at most `db.max_alias_candidates` = 5).
- Plots are drawn in the browser from database data; no PNGs are stored.

## Noise cut (one definition, configurable in `[db]` settings)

A star of a night is stored iff, at its best aperture (values from `*_starstats.parquet`):

1. `n_epochs >= SearchSettings.effective_min_epochs(n_kept_frames)` (the same cut the search uses), and
2. `expected_noise <= db.max_expected_noise` (default 0.05, i.e. 50 mmag predicted per-point noise;
   a photon/background prediction, so it does not reject real variables), and
3. finite `rms`.

Exception: any star that is a candidate of that night's search (`transit_candidate` or
`variability_candidate` in `*_search_metrics.parquet`) is always stored (`db.keep_candidates`,
default true). On T80S 20251104-06 the cut keeps ~97 % of stars.

## Schema (schema `relphot`)

- `night(night_id serial pk, telescope text, night_date date, label text, site_lat, site_lon, site_elev,
  object text, filter text, n_frames int, n_kept int, source_dir text unique, relphot_commit text,
  settings jsonb, noise_cut jsonb, loaded_at timestamptz)`; unique (telescope, label).
- `frame(frame_id bigserial pk, night_id fk, frame_index int, file_name text, file_path text,
  date_obs timestamptz, jd_utc float8, bjd_tdb float8, exptime real, airmass real, fwhm real,
  n_sources int, kept bool)`; unique (night_id, frame_index); index on file_name.
- `object(obj_id bigserial pk, name text unique /* 'RP Jhhmmss.ss+ddmmss.s' */, ra float8, dec float8,
  gaia_id text, mean_mag real, n_nights int, class text check in ('UNC','EXOP','VAR','EXOP+VAR') /* derived */,
  class_source text check in ('auto','manual') /* 'manual' iff exop_source or var_source is */,
  is_exop bool not null default false, is_var bool not null default false,
  exop_source text check in ('auto','manual'), var_source text check in ('auto','manual'),
  n_review_pending int not null default 0, n_nights_reviewed int not null default 0 /* see CLASS rules */,
  var_reviewed_at timestamptz /* schema v15: a person's VAR verdict last set / changed / cleared */,
  period float8 /* days */, period_source text, period_err float8, period_n_nights int,
  duration_lower_limit bool /* duration_h is a minimum: the best transit is incomplete */,
  known bool, source_db text, known_name text, known_type text, known_period float8,
  status text check in ('UNCONFIRMED','CONFIRMED','REJECTED') default 'UNCONFIRMED',
  best_snr real, depth real, duration_h real, amplitude real, n_detections int,
  first_night date, last_night date, neighbour_sep_arcsec real, notes text, updated_at timestamptz)`;
  q3c index `q3c_ang2ipix(ra, dec)`; indexes on class, known, period, mean_mag.
- `star_night(obj_id fk, night_id fk, star_id int, tile int, mag real, best_aperture smallint, rms real,
  expected_noise real, chi2_reduced real, n_epochs int, is_comparison bool,
  err_scale real /* factor lc_err was inflated by; NULL = product predates it, read as 1 */,
  blended bool /* neighbour/blend flags set in enough kept frames */, pk (obj_id, night_id))`;
  unique (night_id, star_id).
- `lightcurve(obj_id, night_id, pk (obj_id, night_id) fk star_night, frame_index smallint[],
  bjd_tdb float8[], flux real[], flux_err real[], flux_raw real[], flag_advisory smallint[])`  — kept epochs
  only, best aperture. `flag_advisory` (schema v16) is parallel to `frame_index`: the FLAGS bits an unguided night
  accepted as advisory at that epoch (0 = none, 16 = a hot pixel within 1 PSF FWHM); NULL when the night was not
  relaxed (every night loaded before v16, T80S, guided ROBO43). Whether and why a night was relaxed is
  `night.settings -> 'flag_relax'` (`active_bits`, `measured_drift_px`; `relphot.flagrelax`, `[flag_relax]`
  setting: ROBO43 and a measured frame drift >= 300 px). The web draws those epochs as orange open diamonds and
  shows "unguided ROBO43: hot-pixel proximity (PSF bit 16) accepted, advisory".
- `detection(det_id bigserial pk, obj_id fk, night_id fk null, mn_run_id fk null,
  kind text check in ('transit','variable','internight','ls_periodic','bls','recurrent'),
  snr real, depth real, tc_bjd_tdb float8, duration_h real, tier smallint, flags text,
  amplitude real, excess real, period float8, fap real, extra jsonb,
  status text check in ('UNCONFIRMED','CONFIRMED','REJECTED') default 'UNCONFIRMED', notes text,
  duration_lower_limit bool not null default false /* EDGE/PARTIAL at load; analyze resets it to (flags OR shape verdict) */,
  origin text not null default 'search' check in ('search','user') /* 'user': a reprocess request's event,
  never deleted by a night reload, never sets is_exop */,
  auto_status text check in ('REJECTED') /* schema v9: NULL = no automatic verdict; set only by
  `analyze`'s cross-candidate check, never by a person */, auto_reason text)`;
  exactly one of night_id / mn_run_id set.
- `catalog_match(obj_id fk, catalog text, name text, type text, period float8, period_err float8 /* NULL if the
  catalogue gives none */, sep_arcsec real, reference text, pk (obj_id, catalog, name))`.
- `transit_shape(det_id pk fk detection on delete cascade, obj_id, tc float8, tc_err, depth real, depth_err,
  t14_h real, t14_err, t14_lower_limit bool not null default false, incomplete_reason text,
  ingress_frac real /* T12/T14 in [0, 0.5] */, ingress_err, chi2_red real, n_points int,
  input text /* 'tied' | 'night' */, converged bool, edge_clip_bjd float8[] /* schema v14: edge epochs excluded
  from the fit */, edge_adjacent bool /* they were the only data beyond the detection's box on that side */,
  n_outside int /* epochs outside the fitted trapezoid */, computed_at)` -- trapezoid fit to one per-night transit.
  For an incomplete event `t14_h` is the observed in-transit span (a lower limit), `t14_err` is NULL and
  `ingress_frac`/`ingress_err` are NULL unless both ingress and egress were observed.
- `transit_coincidence(det_id pk fk detection on delete cascade, night_id fk night on delete cascade, n_similar int,
  n_expected real, p_chance float8, similar_det_ids bigint[] /* nearest in time first */, rejected bool not null,
  computed_at)` (schema v9) -- the numbers behind `detection.auto_status`; one row per per-night search transit
  event with a converged shape; rewritten for a whole night by every `analyze` that touches it.
- `user_night_review(obj_id fk, night_id fk, exop_verdict text check in ('CONFIRMED','REJECTED'),
  var_verdict text check in ('CONFIRMED','REJECTED'), note text, updated_at, pk (obj_id, night_id))`
  -- per-night user verdicts on exoplanet/variable classification; NULL verdict = auto (overridable per night).
  Literature (known planets/variables) always counts and verdicts cannot remove evidence. Verdicts survive
  a reload of the same night; new nights are evaluated automatically.
- `detection_review_orphan(obj_id, night_id, kind, tc_bjd_tdb, status, notes, saved_at)` -- a person's
  detection verdict a night reload could not re-attach to a new detection.
- `transit_match(det_a, det_b, check det_a < det_b, pk (det_a, det_b), both fk detection on delete cascade,
  obj_id, dt_days float8, depth_z real, t14_z real, ingress_z real, chi2 real, dof smallint, p_match real,
  same_telescope bool, commensurate_periods float8[], computed_at)` -- pairwise "matching transits"
  probability; informational only, never merges events or changes a status.
- `period_estimate(est_id bigserial pk, obj_id fk, computed_at, method text /* 'LS' */, input text /* 'tied'|'night' */,
  night_ids int[] /* sorted */, n_nights int, last_night date, baseline_days float8, period float8, period_err float8,
  power real, fap real, lit_period float8, lit_period_err float8, lit_catalog text,
  harmonic real /* P_obs = harmonic * P_lit, one of 0.5, 1, 2 */, delta float8 /* period/harmonic - lit_period */,
  delta_err float8, delta_z real, verify_status text /* schema v5: 'verified', 'no_literature',
  'lit_period_outside_grid', 'no_peak_in_window', 'insufficient_data'; v6 adds 'long_period_needs_tie' */,
  verify_note text /* e.g. "P_lit 217 d > LS max period 1.96 d" */,
  guess float8 /* v6: the user's period guess of an 'LS-guided' row */,
  phase_coverage real /* v6: fraction of 20 phase bins with a point */, n_cycles real /* baseline / period */,
  alias_periods float8[], alias_powers real[] /* v6: alias / next-peak candidates, decreasing power */,
  method check in ('LS','LS-guided'), unique (obj_id, method, night_ids))` -- one row per set of nights (history); an
  object with a literature period gets a row for every re-observation even when it cannot be verified
  (then harmonic/delta are NULL and the period is the data's own global LS peak).
- `reprocess_request(req_id bigserial pk, obj_id fk on delete cascade, kind text check in ('variable','transit'),
  period_guess float8, tc_guess float8 /* BJD_TDB */, width_guess_h real, night_id int null
  /* variable: the only night used, NULL = all nights; transit: the night of tc; ON DELETE CASCADE */,
  note text, status text check in ('queued','running','done','failed') default 'queued', requested_at, started_at,
  finished_at, error text, result jsonb)` -- a variable request needs period_guess > 0, a transit one tc_guess
  and width_guess_h > 0 (table checks); an insert sends `NOTIFY relphot_reprocess`.
- `mn_run(mn_run_id serial pk, stem text unique, labels text[], anchor text, settings jsonb, loaded_at,
  loose_night_ids integer[] not null default '{}' /* schema v10: the run's loose nights */)`;
  `tie(mn_run_id, obj_id, night_id, mag real, mag_err real, pk (mn_run_id, obj_id, night_id))` — the
  night's mean calibrated magnitude from the multi-night tie (`mlc_night_mean_mag`).
- `periodogram(obj_id fk, scope text /* 'night:<night_id>' or 'combined' */, method text check in ('LS','BLS'),
  fmin float8, df float8, n int, power real[], peak_period float8, peak_power real, fap real,
  computed_at, pk (obj_id, scope, method))` — frequency grid f_k = fmin + k*df, cycles/day.
- `schema_version(version int)`.
- Roles: `relphot_owner` (loader), `relphot_ro` (web queries, SELECT only, statement_timeout 30 s);
  the web's manual edits (per-night verdicts, status, notes, period) use a third role `relphot_web` with
  INSERT/UPDATE/DELETE on `user_night_review`, UPDATE on the derived flag columns of `object` (it re-derives
  them itself after an edit) and on `detection.status` / `detection.notes` only, plus INSERT (obj_id, kind, guesses,
  night_id, note only -- never the status or result) on `reprocess_request`.

## Loader (`relphot db ...`, runs on the host, DSN from `RELPHOT_DB_DSN` or `~/.config/relphot/db.env`)

- `relphot db init` — create/upgrade the schema (idempotent, versioned SQL files).
- `relphot db load-night NIGHT_RELPHOT_DIR [--telescope T] [--label YYYYMMDD]` — one transaction; a reload
  deletes that night's star_night/lightcurve/`origin = 'search'` detection rows first. Frames from `night.npz`
  `frame_meta_json` + `ref.npz` `frame_kept`. Objects matched by q3c within `db.match_radius_arcsec`
  (default 1.0"), nearest match, else new object. Light curves from `*_lightcurves.parquet`,
  detections and catalogue matches from `*_search_metrics.parquet`.
- `relphot db load-multinight STEM` — `mn_run`, `tie` (via `_stars.parquet` `star_id_{label}` ->
  star_night -> obj_id), multi-night detections from `multinight_search_metrics.parquet`.
- `relphot db analyze [--all]` — for objects whose data changed (or all): recompute periodograms
  (LS per night and combined; BLS combined for planet hosts when the baseline allows), then
  - transit shapes: for every per-night transit detection a trapezoid fit (tc, depth, T14, ingress fraction,
    one constant baseline; tied flux when a tie covers the night, else per-night flux; window
    tc +/- max(1.5 T14, T14 + 1 h); `scipy.optimize.least_squares`; errors from J^T J scaled by
    max(1, chi2_red)) -> `transit_shape`;
  - matching transits: for each pair of converged fits, z = (x_a - x_b) / sqrt(err_a^2 + err_b^2 + sys^2)
    for depth, T14 and ingress fraction (depth sys = `db.match_depth_sys_frac` x mean depth, plus
    `db.match_depth_sys_frac_cross_telescope` when the telescopes differ; T14/ingress sys default 0),
    chi2 = sum z^2, p_match = chi2.sf(chi2, dof) -> `transit_match`, plus the commensurate periods
    |dt|/k >= `db.match_period_min_days` (at most 50). The T14 term is one-sided when a duration is a
    lower limit L: z = max(0, L - T)/sigma_T against a measured T (no penalty if T >= L); with two
    lower limits there is no duration term (dropped from dof); the ingress term is dropped when either
    event has no ingress fraction;
  - coincident events (after every chunk is committed): the cross-candidate check below, on every night
    that has a transit shape of a target object -> `transit_coincidence`, `detection.auto_status`;
  - period estimate / verification, for every variable or object with a literature variable period: combined
    LS (tied magnitudes when a tie covers the nights, else per-night-normalised flux), global peak;
    with a literature period the LS peak is instead taken in the windows lit_period x h x (1 +/-
    `db.lit_period_window_frac`) for h in (0.5, 1, 2) and verified there (an eclipsing binary found at half
    the catalogued period reports harmonic 0.5); the peak is refined by a 2-harmonic Fourier fit with one
    offset per night (period_err = sigma_f / f^2, scaled by max(1, sqrt(chi2_red))) -> `period_estimate`
    (upserted on (obj_id, method, night_ids): the same nights update, a new set of nights inserts).
    No free trend is fitted to a star's own light curve;
  then CLASS flags (each independently, from the per-night verdicts, literature and detections),
  PERIOD, n_nights, first/last night,
  best_* summaries.
- `relphot db reprocess [--once | --watch] [--poll-seconds 60]` — the worker for the user-guided requests
  (owner role, on the host): `--watch` LISTENs on `relphot_reprocess` with a poll fallback until SIGTERM;
  deployed as the user unit `deploy/systemd/relphotdb-worker.service` (`deploy/install.sh worker`).
- PERIOD priority (`relphot.objperiod.refresh_period`; a manual period, with its error, is left untouched):
  manual > literature period (period_err = catalogue error) > the object's latest
  `method = 'LS'` `period_estimate` (most nights, then latest; not a user-guided nor a `long_period_needs_tie`
  one) with FAP <= `db.ls_fap_threshold` (a significance gate,
  not a precision gate; period_err and period_n_nights from it) > combined BLS (planet host, depth_snr >=
  bls_min_snr) / combined LS with FAP <= 0.01 (variable) > best per-night LS period > NULL;
  `period_source` records which.

## Web (requirements 10-15)

- Query window: CLASS, KNOWN, SOURCE_DB, status, needs_review (objects awaiting per-night review verdicts),
  user_reviewed (objects with at least one verdict set), cone (RA, Dec, radius"), mag, period, SNR, depth,
  tier, n_nights, night date range, telescope, name / Gaia id; advanced read-only SQL box (relphot_ro, timeout).
- Paged sortable results with a Load button per row; CSV export.
- Detail: metadata, catalogue matches, detections; one button per observed night (loads that night's LC;
  hover shows image file name); per-night review table (verdicts, note); "All nights" button (tie-calibrated
  magnitudes when a multi-night run covers the nights, otherwise per-night-normalised flux, labelled as
  untied); phase diagram at PERIOD with editable period and x2 / /2; periodogram panel; manual status / notes.
- Search adds the filters `is_exop`, `is_var` (tri-state), class `EXOP+VAR`, and `min_p_match` (objects with
  any transit pair matching with p >= x), and the result columns `is_exop`, `is_var`, `period_err`,
  `n_transit_events`, `max_p_match`, `n_review_pending`, `n_nights_reviewed` and, for literature variables,
  the latest `period_delta` +/- `period_delta_err` (CSV export included).
- Detail adds a "Transit events" table (night, tc, depth, T14, ingress fraction with errors, tier, flags, and a
  status selector per event, `PATCH /api/detection/{det_id}`; an auto-rejected event shows "REJECTED (auto)" with
  its reason and a collapsible list of its first 20 look-alikes as links to their objects), a "Matching transits" table (pair, dt, z-scores,
  p(match), first commensurate periods) with a note that events are never merged automatically, the trapezoid
  fit drawn over the night's light curve, and a "Period verification" table plus a plot of delta against the
  number of nights.
- Detail adds, below the light-curve plot, a phase diagram of ALL nights (tie-calibrated magnitudes when a
  multi-night run ties >= 2 of them, else per-night flux labelled untied) for variables and any object with a
  PERIOD or guided period: points coloured by night with error bars, a period selector (PERIOD, latest
  estimate, latest guided, literature, a typed value, x2 and /2 buttons, the stored alias candidates as
  buttons), epoch = first epoch or the fitted Fourier phase zero (deepest minimum), the 2-harmonic model curve,
  an optional -0.25..1.25 range, and the phase coverage (a warning below 50 %). `GET /api/object/{id}/phase`
  serves the payload.
- Detail has a RERUN checkbox. Checked, it opens entries (night, EXOP and/or VAR; EXOP: transit centre, or a
  light-curve click, and width 0.1–12 h; VAR: period guess and 'All nights rerun'); 'Add another rerun' adds
  another night's entry; the run button POSTs `{entries:[...], note}` to `/api/object/{id}/reprocess`, which
  validates every entry and queues them atomically (one request per EXOP or VAR). The request history and queue
  depth are polled (`GET /api/object/{id}/reprocess`) and a finished request shows its result; a guided period
  offers "Adopt as period" (`POST /api/object/{id}/adopt_period`: a manual PERIOD with the estimate's error).
- Manual classification is per-night user verdicts (CONFIRMED / REJECTED / auto), stored in
  `user_night_review`. The object-level edit endpoint `PATCH /api/object/{id}` with `is_exop` / `is_var`
  is a shorthand that upserts CONFIRMED/REJECTED verdicts on all nights the object currently has data for;
  `exop_source` / `var_source` = 'auto' resets those verdicts to NULL on all nights. Per-night edits
  use `PUT /api/object/{id}/night/{night_id}/review` to set verdicts directly (its response also lists the
  night's transit and variable detections set to match, `events_updated` / `var_events_updated`); literature
  (known planets/variables) always counts and cannot be removed by a verdict. Verdicts are re-evaluated by
  `refresh_flags`, and `class` / `class_source` and the period are re-derived at once (see "One verdict, two views"). The advanced SQL box reads the new
  tables (`relphot_ro`).

## Loose nights of a multi-night run (schema v10)

A night that would distort the zero-point tie of the others (a cloudy one) is tied *loosely*:
`relphot multinight ... --loose LABEL` (setting `multinight.loose_nights`) ties the other, core, nights exactly as
without it and fits the loose night only to their fixed frame with a low-order surface and its own measured
calibration floor. The run is loaded as one `mn_run` holding all the nights (the core nights' `tie` rows are
identical to a run without the loose night, so it can replace that run: drop the old one with
`drop_mn_run.py`); `mn_run.loose_night_ids` lists the loose `night_id`s. A loose night takes part in the variability
work (inter-night chi2, whose candidates need support from the core nights alone: setting
`multinight.loose_internight_support_p`, Lomb-Scargle, per-night verdict recurrence) but never in the transit work:
no `bls` detection, per-night transit event in the period-compatibility search, or `transit_match` pair uses it.
`db analyze` reads the flag from the run that ties the object (most nights covered, then latest loaded); such a run
counts as tying an object even when a loose night of the object has no `tie` row (the tied series omits it).

## Reference and comparison members (schema v11)

The comparison and reference light curves are built from sets of other stars. Schema v11 stores which stars
contributed to each tile's curves and their individual measurements, to support traceability and web plots.

**Four new tables** (created by migration `011_members.sql`; cascading DELETE from `night_tile`):

- `night_tile`: one row per (night, tile); stores tile bounds (xmin/xmax/ymin/ymax in pixels; named x/y_min/max
  because xmin/xmax are PostgreSQL system columns), core and extended star counts, reference aperture, and the list
  of best apertures used by stars in that tile.
- `tile_lc`: one row per (night, tile, aperture) that was used; stores reference and comparison ensemble curves (arrays
  of length n_frames, indexed by frame_index; NaN where frames were dropped), ensemble sizes, and a count of stored
  comparison members for that pair. `tile_lc` covers every (tile, aperture), but only holds data where some comparison
  or reference member exists.
- `reference_member`: one row per (night, tile, reference star); stores the star's measurements (ra, dec, magnitude),
  its weight in the reference average (normalised inverse-variance; sums to 1 per tile), and its position class
  (in_core: whether the star's core tile matches this reference tile).
- `comparison_member`: one row per (night, tile, aperture, comparison star); stores measurements (ra, dec, magnitude,
  weight), clipping record (n_clipped count and the frame_index values clipped), and the star's normalised light
  curve (full length, NaN where dropped or not in the night's epoch list). Weight is the share of total ensemble
  weight for that (tile, aperture), summing to 1 across all members of the pair; not all members of a tile appear in
  all apertures.

**Data model**:
- Arrays (norm_flux, ref_flux, ens_flux, etc.) are full length (= night.n_frames) and indexed by frame_index; NaN marks
  frames dropped from the night (frame.kept = false) or where the value is undefined.
- star_id is night-local (scope within one night); ra/dec/mag are from the night's star catalog; mag_app = mag + night.zp.
- Members failing the database noise cut are stored with obj_id NULL (cannot be linked to objects) or linked by q3c
  1-arcsecond position match to existing objects.
- norm_flux values are BEFORE decorrelation (as stored in the npz products); the web endpoint applies any decorrelation.
- Reference weight: normalised inverse-variance (1/variance sum to 1 per tile, or 1/n for median_fixed). Comparison
  weight: share of total ensemble weight (1/n for median, or weighted sum of clipped-accept frames).

**Backfill workflow**:
1. Rerun the processing pipeline to recover reference star lists and build member products:
   - `relphot reference` (existing), saving with `--tile-stars` for recovery.
   - `relphot lightcurves` (new: `--no-members` to skip; default includes automatic backfill if ref.npz has tile_ref_flat keys).
   - Or standalone: `relphot members <night>/night.npz <night>/ref.npz <night>/lc/<stem>.npz` -> `<night>/lc/<stem>_members.npz`.
2. Load into the database:
   - `relphot db load-members <night>/relphot [--lc-stem STEM]` reads `*_lightcurves_members.npz` or the given stem.

**Web endpoints** (new in schema v11):
- `GET /api/nights`: list of nights with schema version, n_frames, n_kept, zero point, and has_members flag.
- `GET /api/night/{night_id}/tiles`: night info and tile list (bounds, star counts, apertures).
- `GET /api/night/{night_id}/tiles/references?aperture=A`: reference light curves for all tiles.
- `GET /api/night/{night_id}/tile/{tile}/reference?aperture=A`: tile reference (flux + error).
- `GET /api/night/{night_id}/tile/{tile}/reference/members`: reference stars of a tile (name, mag, weight, in_core).
- `GET /api/night/{night_id}/tile/{tile}/comparison?aperture=A&limit=N&order=FIELD`: tile comparison ensemble and member list (order: mag, weight, rms; limit: default 200, max 1000).
- `GET /api/object/{obj_id}/night/{night_id}/reference` and `/comparison`: object-level wrappers (include target info).

## Coincident events (schema v9)

One planet cannot transit two stars at once. A per-night transit event whose trapezoid fit has many look-alikes on
the SAME night -- other objects' events with the same centre time and a similar T14 and depth -- is a systematic
(on the live data these coincide with seeing excursions and spread uniformly over the detector). It stays a
detection but `relphot db analyze` marks it `auto_status = 'REJECTED'` with `auto_reason` ("too many similar events:
57 other events on this night within +-6 min with similar depth and T14 (expected 21.3 by chance, p=3e-9)").
`detection.status` remains the person's verdict and is never set automatically.

- Judged and counted: the converged `transit_shape` rows of `kind = 'transit'`, `origin = 'search'` detections of
  the night (user-origin events are neither). For events i != j: window `max(coincidence_tc_frac x min(T14),
  coincidence_tc_nsigma x hypot(tc_err), cadence)` (cadence = median spacing of the night's frames; NaN tc_err = 0);
  T14 similar when `|ln(T14_i/T14_j)| < ln(coincidence_t14_ratio)` (a lower-limit T14 is also similar to any
  duration up to that ratio shorter); depth similar when `|ln(|d_i|/|d_j|)| < ln(coincidence_depth_ratio)`.
  n_i counts the shape-similar j within the window.
- Chance baseline: for a centre time uniform over `[lo, hi]` (first/last frame, widened to hold every event) the
  probability of landing within the window of tc_i is pw_ij (truncated at the span's edges); with M_i shape-similar
  events and pbar_i the mean pw_ij, `n_expected = M_i x pbar_i` and `p_chance = P(Binomial(M_i, pbar_i) >= n_i)`.
- Rejected iff `n_i >= coincidence_min_similar` and `p_chance < coincidence_max_p`. Defaults (`[db]`): tc_frac 0.1,
  tc_nsigma 2, t14_ratio 1.5, depth_ratio 2, min_similar 3, max_p 5e-2 (1e-3 until 2026-10; the counts that
  follow are for 1e-3). On the four T80S nights loaded so far it
  rejects 26/119, 258/423, 66/126 and 6/79 events; with tc randomised over the night it rejects < 0.1 events per night.
- Effect on classification (`objflags`, `refresh`): a search detection with `auto_status = 'REJECTED'` whose status
  is UNCONFIRMED (or NULL) is treated like a REJECTED one -- not automatic EXOP evidence, not open for review, not the
  object's best transit. A person's CONFIRMED overrides it; a person's REJECTED stays rejected; per-night verdicts in
  `user_night_review` override as before. `analyze` re-judges the WHOLE night from the stored shapes (not only the
  target objects), so the verdict of an event can change when another object of its night is re-analysed, and
  refreshes the objects whose verdict changed. A night reload deletes the search detections, and with them their
  verdict: run `relphot db analyze` again afterwards.
- After migration 009 run `relphot db analyze --all` once to fill the verdicts of the nights already loaded.

### Edge clip and the shape rules (schema v14)

`robust_clip_series` cannot see the first and last epoch of a night, so a high edge epoch survives it, bends the
baseline and makes the rest of the night look like a dip (the labelled "Bad phot edge" events). `edge_outlier_mask`
(`relphot.numeric`; `[search] lc_clip_sigma` = 6, `edge_clip_max_epochs` = 2, `edge_clip_ref_epochs` = 6, 0 = off)
drops an isolated run of 1-2 edge epochs that deviate by more than 6 robust point-to-point sigmas from the median of
the next 6 (the run must end sharply; a run of 3 or more, a trend or a ramp is never touched). It is applied, ANDed
with `robust_clip_series`, in the transit search (`search_one_star`; the epochs set the informational
`EDGE_OUTLIER` flag bit 16 and `detection.extra['transit_edge_clip_bjd']`), the cross-aperture depth, the
variability metrics and, before the trapezoid fit, in `analyze` (so RERUN shapes exclude them too; stored in
`transit_shape.edge_clip_bjd`, `edge_adjacent`, `n_outside`). The web draws the epochs as grey crosses.

The same per-night pass that writes the coincidence veto (`update_auto_verdicts`) also applies three shape rules
to the search events with a stored shape, and unions the reasons in `auto_reason` (`; `-joined, rule order
coincidence, EDGE_OUTLIER, NO_DIP, NO_BASELINE, VARIABILITY; a person's status always wins; recomputed from scratch, only
changed rows are written, so a re-run is idempotent and a reason goes exactly when its rule stops firing):
`EDGE_OUTLIER` (the fit excluded edge epochs that were the only data beyond the search box on that side), `NO_DIP`
(converged depth < `db.auto_nodip_depth` = 1e-3), `NO_BASELINE` (converged, fewer than
`db.auto_nobaseline_min_epochs` = 5 epochs outside the fitted trapezoid and depth > `db.auto_nobaseline_min_depth`
= 0.2). Read-only replay on the live DB (1598 search events): 118 / 15 / 20 events, union 152 (REJECTED 121,
UNCONFIRMED 31, CONFIRMED 0 of 2).

A fourth rule, `VARIABILITY` (`relphot.dip_variability`, `coincidence.variability_reasons`; not a shape rule: it needs
no `transit_shape` row), rejects a search event when the star's period explains the dip. Eligible: a star with a
period and NO row in `PLANET_CATALOGS` and none of VSX type `EP` (a known planet host is never judged: its period is
a transit period, so neither its catalogue period nor a fitted one is used). The period, in this priority: (1) the
CATALOGUE period, that of the nearest `catalog_match` row outside `PLANET_CATALOGS` with `period > 0` (a VSX `EP`
type is ignored), as catalogued (no refinement; `period_err`, else 1e-4 P, widens the repeat test); for a star a person
confirmed as a variable (`var_verdict = 'CONFIRMED'` on some night), without a catalogue period, (2) `object.period`
when `period_source = 'manual'`, else (3) the object's best `method = 'LS'` `period_estimate` (most nights, then latest;
not `long_period_needs_tie`) with `fap <= db.ls_fap_threshold`, with its `period_err`. A period of kind (2) or (3) is
measured and its harmonic unchecked: an LS peak of an eclipsing binary is often half the orbital period. The repeat test
already covers that (multiples of P contain every multiple of 2P and every odd multiple of P), the phase test does not
(folded at P/2 the primary and the empty half cycle share a phase: half a dip), so for kind (2) and (3) only the phase
test is also tried at 2P (`variability_verdict(try_double=True)`); a catalogue period is used as catalogued. The thresholds
and the behaviour for a catalogue period are unchanged. It fires on the
event's own `tc_bjd_tdb` / `duration_h` when either test does: PHASE (the object's other nights, each with >= 8
epochs after the spike clip, folded at P with one free offset per night, cover >= `db.auto_var_phase_cov_min` = 0.8
of the in-window epochs, predict >= `db.auto_var_phase_ratio_min` = 0.7 of the observed depth and beat a flat baseline
in the window) or REPEAT (>= 1 other search event of the object, on another night, at n P or odd n P/2 from this one
with Poisson-binomial chance probability <= `db.auto_var_repeat_p_max` = 0.01). An event night with fewer than 12
epochs is not judged. The reason names the test(s) with their numbers and where the period comes from (`variability: the
catalogue period P=... d (<catalog>) predicts this dip from N other nights folded (predicted/observed depth ...,
phase coverage ... %)` and/or `... the dip repeats at multiples of the catalogue period ...: k other events at n*P (or
odd n*P/2), chance p=...`; for the other origins `the fitted LS period P=... d (13 nights)` or `the manual period
P=... d`, with `twice ` in front when the fold at 2P fired). A star a person has not confirmed is judged only by
a catalogue period, so confirming it as a variable and re-running `relphot db analyze` is what turns the rule on for it.
Prototype measurement on the live DB (2265 search events): 15 events fire (14 ECL, 1 RR), none of the stars without a
literature period.

`relphot db analyze --keep-vetted` and `relphot db reload-search` leave vetted events alone (`relphot.db.vetted`:
CONFIRMED/REJECTED status or notes, a RERUN event, a supersede link, any event of an object with a
`user_night_review` row for the night): no refit, no automatic verdict, no replacement, no orphan.
`relphot db reload-search` swaps a night's unvetted `variable` detections too (same definition of vetted): the unvetted
`origin = 'search'` ones are deleted and one is inserted, built as `load-night` builds it, for every
`variability_candidate` star of the night's `*_search_metrics.parquet` that has a `star_night` row, except for an object
with a vetted variable detection of that night or a `user_night_review` row for it; the flags of the objects concerned
are refreshed in the same transaction (an object whose only automatic variable detection is gone loses its automatic
`is_var`; a person's per-night VAR verdict or CONFIRMED detection keeps it).

## Repeated transit events (schema v12)

Two transit events of one object that look alike (depth, T14, ingress) may be two transits of the same planet.
`relphot db analyze` (after the coincidence check), `relphot db families` and the reprocess worker score every pair
of the object's ELIGIBLE events, join mutually linked events into candidate FAMILIES and give each the periods its
centre times allow (module `relphot.db.families`). Nothing is merged and no status or class changes (R4); an event
outside every family stays a possible additional signal, and a family only ever records a candidate (R1).

- Eligible: converged `transit_shape` of a per-night transit detection that the person has not REJECTED and that is
  not auto-REJECTED unless CONFIRMED (the `objflags` rule); loose-night events too when `repeat_include_loose`
  (default true; they are flagged `involves_loose`). Objects with more than `repeat_max_family_events` are skipped.
- `repeat_link` (per pair): `p_match` (the `transit_match` z-score probability with T14 floor `repeat_t14_sys_frac`
  and the cross-telescope depth floor for a NEIGHBOUR_BLEND / APERTURE_INCONSISTENT event; a lower-limit T14 is
  one-sided, R6), `p_joint` (likelihood-ratio test of ONE common trapezoid fitted to both light curves against their
  own fits; dof = depth + T14 when neither is a lower limit + ingress when both have one), `n_alias` / `phys_ok`,
  `diurnal`, `linked` (both p >= `repeat_p_min`, or the person said SAME, and not DIFFERENT).
- `repeat_family` / `repeat_family_member`: maximal cliques of the link graph whose centre times share an
  integer-epoch ephemeris (a clique without one is split into its maximal consistent subsets); families may overlap.
  Families are kept whatever the alias statuses are.
- `repeat_ephemeris`: one row per alias P = dt/k (k up to P >= `match_period_min_days`), fitted over all members when
  there are more than two. `status`: `allowed`; `vetoed_density` (P < pi^2 G rho T14^3 / 3 with
  rho = `repeat_rho_max_cgs` = 5 g/cm^3 and the longest member T14, valid for a lower limit); `vetoed_nondetection`
  (on a night of the object the light curve disfavours a transit of the family's smallest depth and its T14 by
  dchi2 > `repeat_veto_dchi2` at EVERY timing within `repeat_n_sigma_window` sigma, where the frames cover it).
  Keyed by (obj_id, family_key, alias_k) and kept as history when the family is recomputed (R3).
- `repeat_decision`: the person's SAME / DIFFERENT per pair of events, keyed by night and centre time (no detection
  FK) so it survives a night reload; the next recompute attaches it to the pair within half a T14. The web role may
  insert / update / delete these rows only. A night reload deletes the families with an event of the night (and the
  links); the ephemeris stays as history; run `relphot db analyze` afterwards.
- `relphot db predict --start D --end D` prints the windows `tc0 + m P +- (n sigma + T14/2)` of the allowed aliases
  (merged per family; `aliases_predicting / aliases_total` tells which windows separate the aliases), from the stored
  rows or, with `--recompute`, computed in memory (SELECTs only).
- Web: `GET /api/object/{id}` carries `repeat_families` (members, links with the person's current decision, every
  alias with its status, `stale` / `stale_reason`, `accepted`) and `repeat_decisions`. A member the person rejected
  since (or auto-rejected unless confirmed) is dropped from the family and the family is marked "stale --
  recomputed at next analyze", as it is after a new verdict; nothing recomputes before `relphot db analyze`.
  `PUT` / `DELETE /api/object/{id}/repeat_link` (body / query: `det_a`, `det_b`; `decision` SAME | DIFFERENT, `note`)
  write `repeat_decision` with the `relphot_web` grants only; `GET /api/repeat/predict?start&end&telescope&obj_id&
  min_alias_frac&accepted_only` (default now .. +10 d) reads the stored ephemerides. `/api/search` has the filter
  `has_repeat_family` and the column `n_repeat_families`. The web-safe helpers live in `relphot.repeat` (no pandas).

## Rerunning after schema v6 (order)

1. `relphot db init` (migration 006), then rebuild/restart the web (`deploy/install.sh web`).
2. `relphot lightcurves` per night (new `lc_err`, `lc_err_raw`, `err_scale`, `blended`).
3. `relphot search` per night (the search reads the inflated `lc_err`: bright-star SNRs fall by their factor),
   `relphot multinight` / `multisearch` (they read the light-curve product too).
4. `relphot db load-night` per night (reload: user detections are kept), `relphot db load-multinight`.
5. `relphot db analyze --all` (long-period series, aliases, coverage), then `deploy/install.sh worker`.

## Raw-data inventory (schema v17)

`relphot.raw_frame` has one row per raw FITS file of an archive (T80S, ROBO43; any other archive is one
more `RawProfile` in `relphot.db.raw_profiles`), whether or not it was ever processed or used. It is filled
by `relphot db scan-raw` on the host (the web container cannot see NFS) and read by the web tab "Raw data".

- **Tables.** `raw_frame` (core header values normalised across instruments, pipeline evidence, derived
  `status`), `raw_header` (full FITS header as jsonb, split off so grids never read it), `raw_rule`
  (manual / marker dispositions), `raw_scan_dir` (incremental-scan bookkeeping), view `raw_night_summary`
  (per night counts by status). `relphot.frame.raw_id` (nullable FK, `ON DELETE SET NULL`) links a loaded
  frame to its raw file; everything downstream (`lightcurve.frame_index`, `star_night`, `detection`, `tie`)
  already hangs off `frame`. Key: `(archive, night_label, file_name)`; `stem` (file name without
  `.fits`/`.fits.fz`) is the join key to `<stem>_proc.fits`. Size + mtime only, no checksum.
- **Header mapping.** `relphot.db.raw_profiles`: per archive an ordered keyword list per core field and
  ordered frame-type rules (T80S: IMAGETYP in HDU 1; ROBO43: IMAGETYP is always LIGHT, only OBJECT says
  bias/dark/flat). `MJD-OBS` is never trusted (some archives write a JD there); `mjd` comes from `DATE-OBS`.
  `scan-raw --renormalise` re-derives the core columns from the stored headers without reading raw files.
- **Status** (`status`, one value per frame; first match wins): `used` / `dropped_relphot` (loaded into
  relphot, kept or not; reasons `quality_dropped`, `flagged`, `not_in_relphot_frames`) / `dropped_astrometry`
  (`astrometry_rms` = residual rms above the pipeline's 0.5 arcsec, or `astrometry_failed`) /
  `failed_reduction` (`status_reason` = the failed step, `read` or one of overscan, trim, bias, dark, flat,
  mask, cosmics, gain, weight; step order taken from `change_log.jsonl`) / `unreadable` (header or integrity
  BAD, only for a frame the pipeline never saw) / `excluded` (a `raw_rule`) / `calibration` (bias, dark, flat,
  focus; reason `calibration_only_night` when the night has no science frame) / `failed_other` (a later
  pipeline stage failed: the night's last `PIPELINE_FAIL: <stage>` or a missing PSF catalogue) / `reduced`
  (pipeline done or partly done, not in relphot) / `not_processed` (`not_yet_processed`: the night has no
  reduced directory; `not_in_pipeline_inputs`: the night was processed but this frame was not an input).
  Pipeline evidence beats a rule that also matches. Detail columns: `proc_state`, `fail_stage`, `fail_step`,
  `fail_message`, `steps_applied/skipped`, `astrom_state` (`solved`, `rejected_rms`, `failed`, `not_run`),
  `phot_state` (`psf_ok`, `failed`, `not_run`), `relphot_state`, `calib_for` (reduced nights whose
  `inputs_all.txt` list a calibration frame).
- **Automatic vs manual.** From files: everything above, plus `UNUSABLE.txt` markers (becomes a
  `source = 'marker'` rule `night_unusable` for science frames, first line as note). Manual:
  `relphot db raw-rule add|list|rm` with a mandatory reason (`night_unusable`, `field_unusable`,
  `block_skipped`, `too_sparse`, `too_bad_quality`, `other`) and note; a rule without `--frame-type` covers
  science frames only; `--before/--after` bound `DATE-OBS` (UTC). Adding or removing a rule recomputes the
  statuses at once.
- **Paths.** Status files hold staging paths (`/ssdsto1/...`); they are ignored. Frames are keyed by night
  directory + stem and product paths are rebuilt from the permanent reduced directory.
- **Scan.** `relphot db scan-raw [--archive A] [--night N] [--root /mnt/sto01] [--force] [--renormalise]
  [--no-link] [--dry-run] [--workers 8]`. Headers are read only for new or changed files (size, mtime in
  ms); status files only when the reduced directory changed. `--dry-run` uses no database (no manual rules,
  no relphot link). `load-night` and `reload-search` call the same link pass for their night.
- **Web.** Tab "Raw data": per-night grid with counts by status, drill-down to frames, header viewer, rules;
  `/api/raw/{facets,nights,frames,frames.csv,frame/{id},rules}`, all read-only (an empty answer plus a note
  when the schema is older than v17). Rules are never edited from the web.

Rules to record once, against the live database after `relphot db init` and a first `scan-raw`:

```
relphot db raw-rule add --archive T80S --night 20260119 --frame-type science --before 2026-01-20T03:00:00Z --reason block_skipped --note "first block (12 frames, 02:09-02:34 UT) skipped by user; only the second block was processed"
relphot db raw-rule add --archive T80S --object MC0092 --reason field_unusable --note "too sparse and too few for long-term variability (user 2026-12-03)"
```

## Build order

1. podman + quadlet units, db image with q3c, schema + roles.
2. Loader + noise cut, tests on synthetic fixtures.
3. `analyze` + periodogram storage.
4. Multi-night loader.
5. Web API.
6. Web front end.
7. Backfill T80S 20251104/05/06 and ROBO43 20250911; verify counts; pg_dump backup timer; README.
8. Schema v4 (`004_classification.sql`): independent EXOP/VAR flags, transit shapes and pairwise matching,
   period verification history; then `relphot search` (for the ON_VARIABLE flag) and `relphot db analyze --all`.
9. Schema v6 (`006_guided.sql`): error inflation, user-guided reprocessing (queue, worker, user detections,
   guided estimates), phase diagram, long-period analysis; see "Rerunning after schema v6".
