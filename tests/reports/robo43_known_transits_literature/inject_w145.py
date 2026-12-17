import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, pandas as pd
from relphot.db import connect
from models import *
import fitlib as F
conn=connect(); conn.read_only=True; cur=conn.cursor()
cur.execute("select l.obj_id,o.class,l.bjd_tdb,l.flux,l.flux_err from relphot.lightcurve l join relphot.object o using(obj_id) where l.night_id=5")
rows=cur.fetchall(); print(len(rows))
u=ld(W145['teff'],'R'); START=(2460930.64353,None,0.801)
pars=dict(W145); pars.update(W145_VARIANTS['Kokori2023 (k=0.108, a/R=8.09, i=83.3)'])
out=[]
for oid,cl,b,f,e in rows:
    if oid in (2762,): continue
    b=np.asarray(b,float); f=np.asarray(f,float); e=np.asarray(e,float)
    g=np.isfinite(f)&np.isfinite(e)&(e>0)&(f>0); b,f,e=b[g],f[g],e[g]
    if len(b)<250: continue
    w=np.abs(b-START[0])<=1.8/24
    if w.sum()<120: continue
    y=f/np.median(f); ee=e/np.median(f)
    if not (0.003<=np.median(ee[w])<0.008): continue
    mod=model_flux(b,pars,W145['tc_pred'],u,nsub=1)
    r=F.prod_fit(b,y*mod,ee,*START,force_complete=True)
    if r['converged']: out.append(dict(obj=oid,med_err=np.median(ee[w]),tc=r['tc'],depth=r['depth'],t14=r['t14_h'],ing=r['ingress_frac']))
df=pd.DataFrame(out); df.to_csv('w145_injection.csv',index=False)
dt=(df.tc-W145['tc_pred'])*1440
print('N',len(df)); print('tc-inj (min): median %.2f std %.2f'%(dt.median(),dt.std()))
print('depth: median %.5f std %.5f (noise-free expected 0.00662); frac>=0.00974: %.3f'%(df.depth.median(),df.depth.std(),(df.depth>=0.009739).mean()))
print('T14 h: median %.3f std %.3f ; frac<=0.887: %.3f'%(df.t14.median(),df.t14.std(),(df.t14<=0.8866).mean()))
print('ing: median %.3f std %.3f'%(df.ing.median(),df.ing.std()))
