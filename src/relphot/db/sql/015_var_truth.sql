-- relphot results database, schema version 15: one truth for a night's VAR verdict, and a retry of
-- the period fit after a verdict.
--
-- A night's VAR verdict (relphot.user_night_review.var_verdict) and the status of that object's
-- per-night variability events on that night (relphot.detection, kind 'variable'; the other
-- NIGHT_VAR_KINDS belong to a multi-night run) are now ONE value, kept equal by every write, like
-- the EXOP verdict and the transit events (relphot.objflags.sync_night_from_events,
-- plan_night_to_events). This migration brings the rows stored before into agreement.
-- Night -> events first, since the verdict is what the person set: REJECTED rejects every active
-- event of the night; CONFIRMED confirms those a person did not reject (all of them when every
-- one was rejected). Then events -> night for a night with no VAR verdict whose events carry one
-- (CONFIRMED if any event is, else REJECTED if all are): that night gets the verdict.

UPDATE relphot.detection d SET status = r.var_verdict
FROM relphot.user_night_review r
WHERE r.var_verdict IS NOT NULL
  AND d.obj_id = r.obj_id AND d.night_id = r.night_id
  AND d.kind IN ('variable', 'internight', 'ls_periodic', 'recurrent')
  AND d.superseded_by IS NULL
  AND d.status IS DISTINCT FROM r.var_verdict
  AND (
      r.var_verdict = 'REJECTED'
      OR COALESCE(d.status, 'UNCONFIRMED') <> 'REJECTED'
      OR NOT EXISTS (
          SELECT 1 FROM relphot.detection o
          WHERE o.obj_id = d.obj_id AND o.night_id = d.night_id
            AND o.kind IN ('variable', 'internight', 'ls_periodic', 'recurrent')
            AND o.superseded_by IS NULL AND COALESCE(o.status, 'UNCONFIRMED') <> 'REJECTED'
      )
  );

INSERT INTO relphot.user_night_review (obj_id, night_id, var_verdict)
SELECT obj_id, night_id,
       CASE WHEN bool_or(state = 'CONFIRMED') THEN 'CONFIRMED' ELSE 'REJECTED' END
FROM (
    SELECT d.obj_id, d.night_id, COALESCE(d.status, 'UNCONFIRMED') AS state
    FROM relphot.detection d
    WHERE d.night_id IS NOT NULL AND d.superseded_by IS NULL
      AND d.kind IN ('variable', 'internight', 'ls_periodic', 'recurrent')
) events
GROUP BY obj_id, night_id
HAVING bool_or(state = 'CONFIRMED') OR bool_and(state = 'REJECTED')
ON CONFLICT (obj_id, night_id) DO UPDATE SET var_verdict = EXCLUDED.var_verdict, updated_at = now()
WHERE relphot.user_night_review.var_verdict IS NULL;

-- var_reviewed_at: when a person's VAR verdict of the object was last set, changed or cleared (the
-- web and relphot.objflags.stamp_var_reviewed). `relphot db analyze` (no --all) re-targets an object
-- whose stamp is newer than its oldest periodogram, so its LS + Fourier period estimate (and the
-- VARIABILITY check of its nights) is redone once after a verdict; clearing a verdict deletes the
-- review row, so the row's own updated_at cannot say it. Existing verdicts are stamped with the time
-- of their review row: an object confirmed after its last analysis is re-targeted by the next one.
ALTER TABLE relphot.object ADD COLUMN var_reviewed_at timestamptz;

UPDATE relphot.object o SET var_reviewed_at = r.last_review
FROM (
    SELECT obj_id, max(updated_at) AS last_review FROM relphot.user_night_review
    WHERE var_verdict IS NOT NULL GROUP BY obj_id
) r
WHERE o.obj_id = r.obj_id;

-- the web stamps it itself, in the transaction of the verdict
GRANT UPDATE (var_reviewed_at) ON relphot.object TO relphot_web;
