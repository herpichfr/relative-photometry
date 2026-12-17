import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, pandas as pd
from relphot.db import connect
from models import *
import fitlib as F
conn=connect(); conn.read_only=True; cur=conn.cursor()
cur.execute("select l.obj_id,o.class,o.known_name,l.bjd_tdb,l.flux,l.flux_err from relphot.lightcurve l join relphot.object o using(obj_id) where l.night_id=4")
rows=cur.fetchall()
u=ld(W4['teff'],'V')
START=(2460928.609707318,0.031263106,1.15)
out=[]
TCI=W4['tc_tess']
# reference: injection into the target's own timestamps
for oid,cl,kn,b,f,e in rows:
    if oid==2484: continue
    b=np.asarray(b,float); f=np.asarray(f,float); e=np.asarray(e,float)
    g=np.isfinite(f)&np.isfinite(e)&(e>0)&(f>0); b,f,e=b[g],f[g],e[g]
    if len(b)<300: continue
    w=np.abs(b-START[0])<=2.15/24
    if w.sum()<250: continue
    m=np.median(f); y=f/m; ee=e/m
    if not (0.010<=np.median(ee[w])<0.030): continue
    mod=model_flux(b,W4,TCI,u,nsub=1)
    r_inj=F.prod_fit(b,y*mod,ee,*START,force_complete=True)
    r_bare=F.prod_fit(b,y,ee,*START,force_complete=True)
    out.append(dict(obj=oid,cls=cl,known=kn,med_err=np.median(ee[w]),n=int(w.sum()),
        tc=r_inj['tc'],depth=r_inj['depth'],t14=r_inj['t14_h'],ing=r_inj['ingress_frac'],conv=r_inj['converged'],
        bare_depth=r_bare['depth'],bare_t14=r_bare['t14_h'],bare_tc=r_bare['tc']))
df=pd.DataFrame(out); df.to_csv('w4_injection.csv',index=False)
df=df[df.conv]
print('N stars',len(df))
dt=(df.tc-TCI)*1440
print('recovered tc-inj (min): median %.2f  std %.2f ; frac >= +9.4 min: %.3f'%(dt.median(),dt.std(),(dt>=9.4).mean()))
print('recovered depth: median %.4f std %.4f (input model peak 0.02904, expected-noise-free 0.02753) ; frac >= 0.03232: %.3f'%(df.depth.median(),df.depth.std(),(df.depth>=0.03232).mean()))
print('recovered T14 h: median %.3f std %.3f (model 2.166) ; frac <= 1.584: %.3f'%(df.t14.median(),df.t14.std(),(df.t14<=1.584).mean()))
print('joint: T14<=1.584 & depth>=0.0323: %.3f ; T14<=1.584 & tc>=+9.4: %.3f'%(((df.t14<=1.584)&(df.depth>=0.03232)).mean(),((df.t14<=1.584)&(dt>=9.4)).mean()))
print('T14<=1.7: %.3f'%((df.t14<=1.7).mean()))
print(df[['depth','t14','ing']].describe().T)
