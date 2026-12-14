#!/bin/bash
# archive every human verdict (detection status/notes, user_night_review, object status/notes) as CSV before the DB wipe
set -euo pipefail
D=/home/herpich/Dropbox/relative-photometry/tests/reports/flatfix_all
q() { podman exec -i relphotdb-db psql -U postgres -d relphot -v ON_ERROR_STOP=1 -c "\copy ($1) to stdout with csv header" > $D/$2; echo "$2 $(($(wc -l < $D/$2) - 1)) rows"; }
q "select d.det_id, n.telescope, n.night_date, d.night_id, d.mn_run_id, d.obj_id, o.gaia_id, o.ra, o.dec, d.kind, d.tc_bjd_tdb, d.duration_h, d.snr, d.depth, d.origin, d.status, d.auto_status, d.auto_reason, d.notes from relphot.detection d join relphot.object o using (obj_id) left join relphot.night n using (night_id) where d.status <> 'UNCONFIRMED' or d.notes is not null order by d.det_id" vetting_detections_20261013.csv
q "select r.*, n.telescope, n.night_date, o.gaia_id, o.ra, o.dec from relphot.user_night_review r join relphot.night n using (night_id) join relphot.object o using (obj_id) order by r.night_id, r.obj_id" vetting_night_reviews_20261013.csv
q "select obj_id, name, gaia_id, ra, dec, class, status, notes, is_exop, is_var, exop_source, var_source from relphot.object where coalesce(status,'UNCONFIRMED') <> 'UNCONFIRMED' or notes is not null order by obj_id" vetting_objects_20261013.csv
