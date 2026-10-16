"""Drop one relphot night completely (incl. vetted detections and reviews) and refresh the objects it touched.

    python drop_night.py NIGHT_ID TELESCOPE LABEL [--apply]

Default is a dry run: everything runs in one transaction that is rolled back.  Pattern of
multinight/drop_mn_run.py; orphan-object predicate of relphot.db.load_night (lines ~1058-1084).
The night's multinight run (mn_run) is NOT dropped here: drop it with drop_mn_run.py after the new tie.
"""
import sys
import time
from relphot.config import load_settings
from relphot.db.connect import connect
from relphot.db.refresh import refresh_objects

NID, TEL, LABEL = int(sys.argv[1]), sys.argv[2], sys.argv[3]
APPLY = "--apply" in sys.argv
s = load_settings(None).db
t0 = time.time()


def counts(cur):
    out = {}
    for name, q in [
        ("night", "SELECT count(*) FROM relphot.night WHERE night_id=%(n)s"),
        ("frame", "SELECT count(*) FROM relphot.frame WHERE night_id=%(n)s"),
        ("star_night", "SELECT count(*) FROM relphot.star_night WHERE night_id=%(n)s"),
        ("detection", "SELECT count(*) FROM relphot.detection WHERE night_id=%(n)s"),
        ("tie", "SELECT count(*) FROM relphot.tie WHERE night_id=%(n)s"),
        ("user_night_review", "SELECT count(*) FROM relphot.user_night_review WHERE night_id=%(n)s"),
        ("period_estimate", "SELECT count(*) FROM relphot.period_estimate WHERE %(n)s = ANY(night_ids)"),
        ("periodogram_night", "SELECT count(*) FROM relphot.periodogram WHERE scope='night:' || %(n)s"),
        ("objects_total", "SELECT count(*) FROM relphot.object"),
        ("objects_without_star_night", "SELECT count(*) FROM relphot.object o WHERE NOT EXISTS "
                                       "(SELECT 1 FROM relphot.star_night sn WHERE sn.obj_id=o.obj_id)"),
    ]:
        cur.execute(q, {"n": NID})
        out[name] = cur.fetchone()[0]
    cur.execute("SELECT night_id, status, count(*) FROM relphot.detection WHERE night_id<>%(n)s AND "
                "(status IN ('CONFIRMED','REJECTED') OR notes IS NOT NULL) GROUP BY 1,2 ORDER BY 1,2", {"n": NID})
    out["vetted_other_nights"] = cur.fetchall()
    return out


with connect() as conn, conn.cursor() as cur:
    cur.execute("SELECT telescope, label, source_dir FROM relphot.night WHERE night_id=%s", (NID,))
    row = cur.fetchone()
    if row is None or row[0] != TEL or row[1] != LABEL:
        sys.exit(f"night {NID} is {row}, expected telescope {TEL} label {LABEL}: refusing")
    print("night:", row, flush=True)
    before = counts(cur)
    print("before:", {k: v for k, v in before.items() if k != "vetted_other_nights"}, flush=True)
    cur.execute("SELECT obj_id FROM relphot.star_night WHERE night_id=%(n)s UNION "
                "SELECT obj_id FROM relphot.detection WHERE night_id=%(n)s UNION "
                "SELECT obj_id FROM relphot.user_night_review WHERE night_id=%(n)s", {"n": NID})
    objs = [r[0] for r in cur.fetchall()]
    print("objects touched:", len(objs), flush=True)
    cur.execute("DELETE FROM relphot.repeat_family WHERE fam_id IN (SELECT m.fam_id FROM relphot.repeat_family_member m "
                "JOIN relphot.detection d ON d.det_id=m.det_id WHERE d.night_id=%s)", (NID,))
    print("repeat_family deleted:", cur.rowcount, flush=True)
    cur.execute("DELETE FROM relphot.period_estimate WHERE %s = ANY(night_ids)", (NID,))
    print("period_estimate deleted:", cur.rowcount, flush=True)
    cur.execute("DELETE FROM relphot.periodogram WHERE scope=%s", (f"night:{NID}",))
    print("periodogram (night scope) deleted:", cur.rowcount, flush=True)
    cur.execute("DELETE FROM relphot.detection_review_orphan WHERE night_id=%s", (NID,))
    print("detection_review_orphan deleted:", cur.rowcount, flush=True)
    cur.execute("DELETE FROM relphot.night WHERE night_id=%s", (NID,))      # cascades: frame, star_night, detection, ...
    print("night deleted:", cur.rowcount, f"({time.time() - t0:.0f} s)", flush=True)
    cur.execute("UPDATE relphot.object SET data_updated_at=now() WHERE obj_id=ANY(%s)", (objs,))
    refresh_objects(conn, objs, bls_min_snr=s.bls_min_snr, ls_fap_threshold=s.ls_fap_threshold,
                    class_multinight_kinds=s.class_multinight_kinds)
    print(f"refreshed {len(objs)} objects ({time.time() - t0:.0f} s)", flush=True)
    cur.execute("DELETE FROM relphot.periodogram p USING relphot.object o WHERE o.obj_id=p.obj_id AND p.obj_id=ANY(%s) "
                "AND p.scope='combined' AND NOT (o.is_exop OR o.is_var OR EXISTS "
                "(SELECT 1 FROM relphot.detection d WHERE d.obj_id=o.obj_id))", (objs,))
    print("stale combined periodograms deleted:", cur.rowcount, flush=True)
    cur.execute("""DELETE FROM relphot.object o WHERE o.obj_id=ANY(%s)
        AND o.class_source IS DISTINCT FROM 'manual' AND o.exop_source IS DISTINCT FROM 'manual'
        AND o.var_source IS DISTINCT FROM 'manual' AND o.period_source IS DISTINCT FROM 'manual'
        AND COALESCE(o.status,'UNCONFIRMED')='UNCONFIRMED' AND o.notes IS NULL
        AND NOT EXISTS (SELECT 1 FROM relphot.star_night sn WHERE sn.obj_id=o.obj_id)
        AND NOT EXISTS (SELECT 1 FROM relphot.detection d WHERE d.obj_id=o.obj_id AND d.origin='user')
        AND NOT EXISTS (SELECT 1 FROM relphot.reprocess_request r WHERE r.obj_id=o.obj_id)
        AND NOT EXISTS (SELECT 1 FROM relphot.user_night_review r WHERE r.obj_id=o.obj_id)
        AND NOT EXISTS (SELECT 1 FROM relphot.repeat_decision r WHERE r.obj_id=o.obj_id)""", (objs,))
    print("orphan objects deleted:", cur.rowcount, flush=True)
    after = counts(cur)
    print("after:", {k: v for k, v in after.items() if k != "vetted_other_nights"}, flush=True)
    same = before["vetted_other_nights"] == after["vetted_other_nights"]
    print("other nights' vetted detections unchanged:", same, flush=True)
    if not same:
        conn.rollback()
        sys.exit("vetted detections of other nights changed: rolled back")
    if APPLY:
        conn.commit()
        print(f"COMMITTED ({time.time() - t0:.0f} s)")
    else:
        conn.rollback()
        print(f"DRY RUN: rolled back ({time.time() - t0:.0f} s)")
