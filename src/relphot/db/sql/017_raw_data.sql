-- relphot results database, schema version 17: raw-data inventory (docs/DB_PLAN.md, "Raw-data inventory").
--
-- relphot.raw_frame has one row per raw FITS file of an archive (T80S, ROBO43, ...), whether or not
-- it was ever processed: the core header values normalised across instruments (relphot.db.raw_profiles),
-- the pipeline evidence read from the reduced night directory (relphot.db.scan_raw) and a derived,
-- single-column `status` (+ `status_reason`) saying what became of the frame. raw_header keeps the full
-- FITS header; raw_rule holds the manual / marker dispositions ("night unusable", "field unusable", "block
-- skipped", ...) that explain why a science frame was never processed; raw_scan_dir is the incremental
-- scan bookkeeping. relphot.frame.raw_id links a loaded frame back to its raw file.
--
-- Filled by `relphot db scan-raw` and `relphot db raw-rule`; the web role only reads.

CREATE TABLE relphot.raw_rule (
    rule_id       serial PRIMARY KEY,
    archive       text NOT NULL,
    night_label   text,
    object        text,
    frame_type    text,
    date_obs_from timestamptz,
    date_obs_to   timestamptz,
    reason        text NOT NULL CHECK (reason IN (
                      'night_unusable', 'field_unusable', 'block_skipped',
                      'too_sparse', 'too_bad_quality', 'other')),
    note          text NOT NULL,
    source        text NOT NULL CHECK (source IN ('manual', 'marker')),
    active        boolean NOT NULL DEFAULT true,
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- one UNUSABLE.txt marker rule per (archive, night)
CREATE UNIQUE INDEX raw_rule_marker_idx ON relphot.raw_rule (archive, night_label)
    WHERE source = 'marker';

CREATE TABLE relphot.raw_frame (
    raw_id              bigserial PRIMARY KEY,
    archive             text NOT NULL,
    night_label         text NOT NULL,
    file_name           text NOT NULL,
    stem                text NOT NULL,
    raw_path            text NOT NULL,
    size_bytes          bigint,
    mtime               timestamptz,
    present             boolean NOT NULL DEFAULT true,
    telescope           text,
    instrument          text,
    frame_type          text NOT NULL CHECK (frame_type IN (
                            'science', 'bias', 'dark', 'flat', 'focus', 'other', 'unknown')),
    object              text,
    filter              text,
    exptime             real,
    date_obs            timestamptz,
    mjd                 double precision,
    ra_deg              double precision,
    dec_deg             double precision,
    airmass             real,
    ccd_temp            real,
    naxis1              integer,
    naxis2              integer,
    header_ok           boolean NOT NULL DEFAULT true,
    header_error        text,
    -- pipeline evidence (read from the reduced night directory; NULL = none)
    proc_state          text CHECK (proc_state IN ('reduced', 'reduced_degraded', 'reduce_failed')),
    fail_stage          text CHECK (fail_stage IN (
                            'integrity', 'reduce', 'astrometry', 'photometry', 'forced', 'psf',
                            'relphot', 'other')),
    fail_step           text,
    fail_message        text,
    steps_applied       text[],
    steps_skipped       text[],
    astrom_state        text CHECK (astrom_state IN ('not_run', 'solved', 'rejected_rms', 'failed')),
    astrom_rms_arcsec   real,
    fwhm_arcsec         real,
    phot_state          text CHECK (phot_state IN ('not_run', 'psf_ok', 'failed')),
    integrity_state     text CHECK (integrity_state IN ('ok', 'bad')),
    relphot_state       text NOT NULL DEFAULT 'not_loaded'
                            CHECK (relphot_state IN ('not_loaded', 'kept', 'dropped')),
    relphot_reason      text,
    product_path        text,
    forced_catalog_path text,
    calib_for           text[],
    evidence_source     text,
    -- derived by relphot.db.raw_status.derive_status
    status              text NOT NULL DEFAULT 'not_processed' CHECK (status IN (
                            'used', 'dropped_relphot', 'dropped_astrometry', 'failed_reduction',
                            'failed_other', 'excluded', 'reduced', 'not_processed',
                            'calibration', 'unreadable')),
    status_reason       text,
    status_note         text,
    rule_id             integer REFERENCES relphot.raw_rule (rule_id) ON DELETE SET NULL,
    scanned_at          timestamptz,
    UNIQUE (archive, night_label, file_name)
);

CREATE INDEX raw_frame_night_idx ON relphot.raw_frame (archive, night_label);
CREATE INDEX raw_frame_stem_idx ON relphot.raw_frame (stem);
CREATE INDEX raw_frame_object_idx ON relphot.raw_frame (object);
CREATE INDEX raw_frame_date_obs_idx ON relphot.raw_frame (date_obs);
CREATE INDEX raw_frame_status_idx ON relphot.raw_frame (status);
CREATE INDEX raw_frame_type_idx ON relphot.raw_frame (frame_type);
CREATE INDEX raw_frame_q3c_idx ON relphot.raw_frame (q3c_ang2ipix(ra_deg, dec_deg));

CREATE TABLE relphot.raw_header (
    raw_id bigint PRIMARY KEY REFERENCES relphot.raw_frame (raw_id) ON DELETE CASCADE,
    header jsonb NOT NULL
);

CREATE TABLE relphot.raw_scan_dir (
    archive       text NOT NULL,
    night_label   text NOT NULL,
    dir_path      text NOT NULL,
    n_files       integer,
    n_ignored     integer,
    dir_mtime     timestamptz,
    scanned_at    timestamptz,
    reduced_dir   text,
    status_mtime  double precision,
    PRIMARY KEY (archive, night_label)
);

ALTER TABLE relphot.frame ADD COLUMN raw_id bigint
    REFERENCES relphot.raw_frame (raw_id) ON DELETE SET NULL;
CREATE INDEX frame_raw_id_idx ON relphot.frame (raw_id);

CREATE VIEW relphot.raw_night_summary AS
SELECT r.archive,
       r.night_label,
       min(r.telescope) AS telescope,
       count(*) AS n_files,
       count(*) FILTER (WHERE r.frame_type = 'science') AS n_science,
       count(*) FILTER (WHERE r.frame_type IN ('bias', 'dark', 'flat', 'focus')) AS n_calibration,
       min(r.date_obs) AS first_obs,
       max(r.date_obs) AS last_obs,
       array_agg(DISTINCT r.object) FILTER (
           WHERE r.frame_type = 'science' AND r.object IS NOT NULL) AS objects,
       count(*) FILTER (WHERE r.status = 'used') AS n_used,
       count(*) FILTER (WHERE r.status = 'dropped_relphot') AS n_dropped_relphot,
       count(*) FILTER (WHERE r.status = 'dropped_astrometry') AS n_dropped_astrometry,
       count(*) FILTER (WHERE r.status = 'failed_reduction') AS n_failed_reduction,
       count(*) FILTER (WHERE r.status = 'failed_other') AS n_failed_other,
       count(*) FILTER (WHERE r.status = 'reduced') AS n_reduced,
       count(*) FILTER (WHERE r.status = 'excluded') AS n_excluded,
       count(*) FILTER (WHERE r.status = 'not_processed') AS n_not_processed,
       count(*) FILTER (WHERE r.status = 'unreadable') AS n_unreadable,
       min(n.night_id) AS night_id,
       min(n.n_frames) AS night_n_frames,
       min(n.n_kept) AS night_n_kept,
       min(d.reduced_dir) AS reduced_dir
FROM relphot.raw_frame r
LEFT JOIN relphot.night n ON n.telescope = r.archive AND n.label = r.night_label
LEFT JOIN relphot.raw_scan_dir d ON d.archive = r.archive AND d.night_label = r.night_label
WHERE r.present
GROUP BY r.archive, r.night_label;

GRANT SELECT ON relphot.raw_frame, relphot.raw_header, relphot.raw_rule, relphot.raw_scan_dir,
    relphot.raw_night_summary TO relphot_ro, relphot_web;
