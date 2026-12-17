import numpy as np, pickle
from relphot.db import connect
conn = connect(); conn.read_only = True
cur = conn.cursor()
D="/ssdsto1/data/mnt/wasp_lit/"
for name, obj, night in (("w4",2484,4),("w145",2762,5)):
    cur.execute("select frame_index,bjd_tdb,flux,flux_err,flux_raw,flag_advisory from relphot.lightcurve where obj_id=%s and night_id=%s",(obj,night))
    r = cur.fetchall()
    assert len(r)==1
    fi,bjd,fl,fe,fr_,adv = [np.asarray(x) if x is not None else None for x in r[0]]
    print(name, len(fi), None if adv is None else adv.dtype)
    cur.execute("select frame_index,bjd_tdb,exptime,airmass,fwhm,n_sources,kept,file_name from relphot.frame where night_id=%s order by frame_index",(night,))
    fr = cur.fetchall()
    print(len(fr), fr[0], fr[-1])
    pickle.dump(dict(fi=fi,bjd=bjd,flux=fl,err=fe,raw=fr_,adv=adv,frames=fr), open(D+f"{name}_data.pkl","wb"))
cur.execute("select obj_id,name,ra,dec,gaia_id,mean_mag,known_name,neighbour_sep_arcsec,notes from relphot.object where obj_id in (2484,2762)")
for r in cur.fetchall(): print(r)
