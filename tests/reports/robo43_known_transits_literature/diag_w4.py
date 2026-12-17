import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, json, pandas as pd
from scipy.optimize import least_squares
from scipy import stats
from models import *
import fitlib as F
d=F.load('w4'); g=np.isfinite(d['flux'])&np.isfinite(d['err'])&(d['err']>0)&(d['flux']>0)
t=d['bjd'][g]; med=np.median(d['flux'][g]); y=d['flux'][g]/med; e=d['err'][g]/med; fi=d['fi'][g]
TCDET=2460928.609707318; D0=1.15/24
u=ld(W4['teff'],'V')
def window(mode):
    if mode=='prod': return np.abs(t-TCDET)<=max(1.5*D0,D0+1/24)
    return np.ones(len(t),bool)
def trap(t,tc,t14,fr):
    half=.5*t14; tau=max(fr*t14,1e-3*t14); return np.clip((half-np.abs(t-tc))/tau,0,1)
def poly(tt,c): return sum(ci*tt**i for i,ci in enumerate(c))
def fit(kind,order,mode,tc0=2460928.6028,fixed_shape_tc=None):
    w=window(mode); tt=t[w]; yy=y[w]; ee=e[w]; tref=tt.mean(); x=(tt-tref)
    # pre-compute LD model on fine grid for speed (interpolate in time since tc)
    grid=np.linspace(-0.12,0.12,1201); lm=1-model_flux(grid+0.0,W4,0.0,u,nsub=3)  # deficit vs dt (days) -- tc=0
    def deficit(dt): return np.interp(dt,grid,lm,left=0,right=0)
    nb=order+1
    if kind=='lit':
        x0=np.r_[tc0-tref,1.0,[1.0]+[0.0]*order]; lo=np.r_[-0.1,0.0,[0.1]+[-1]*order]; hi=np.r_[0.1,5.0,[10]+[1]*order]
        def mod(p): return poly(x,p[2:])*(1-p[1]*deficit(x-p[0]))
        names=['tc_rel','depth_scale']+['c%d'%i for i in range(nb)]
    else:
        x0=np.r_[tc0-tref,0.03,2.0/24,0.2,[1.0]+[0.0]*order]; lo=np.r_[-0.1,1e-4,0.3/24,0.0,[0.1]+[-1]*order]; hi=np.r_[0.1,0.5,0.25,0.5,[10]+[1]*order]
        def mod(p): return poly(x,p[4:])*(1-p[1]*trap(x,p[0],p[2],p[3]))
        names=['tc_rel','depth','t14','ingress']+['c%d'%i for i in range(nb)]
    def res(p): return (yy-mod(p))/ee
    best=None
    for s in range(12):
        rng=np.random.default_rng(s)
        p0=x0.copy()
        if s>0:
            p0[0]+=rng.normal(0,0.02); 
            if kind=='trap': p0[2]=rng.uniform(0.04,0.1); p0[3]=rng.uniform(0.05,0.45); p0[1]=rng.uniform(0.015,0.04)
        p0=np.clip(p0,lo+1e-9,hi-1e-9)
        try: r=least_squares(res,p0,bounds=(lo,hi),x_scale=np.maximum(np.abs(p0),0.01))
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    r=best; chi2=2*r.cost; n=len(yy); k=len(r.x); dof=n-k; chi2r=chi2/dof
    J=r.jac; cov=np.linalg.pinv(J.T@J)*max(1,chi2r); err=np.sqrt(np.abs(np.diag(cov)))
    out=dict(kind=kind,order=order,mode=mode,n=n,npar=k,chi2=chi2,chi2r=chi2r,bic=chi2+k*math.log(n),aic=chi2+2*k)
    for nm,v,er in zip(names,r.x,err): out[nm]=v; out[nm+'_err']=er
    out['tc']=tref+r.x[0]; out['model']=mod(r.x); out['tt']=tt; out['yy']=yy; out['ee']=ee
    return out
if __name__=='__main__':
    rows=[]; 
    for mode in ('prod','full'):
        for kind in ('lit','trap'):
            for order in (0,1,2):
                o=fit(kind,order,mode); rows.append(o)
                s=f"{mode:5s} {kind:4s} poly{order}: n={o['n']} chi2={o['chi2']:.1f} chi2r={o['chi2r']:.3f} BIC={o['bic']:.1f} tc={o['tc']:.6f}+-{o['tc_rel_err']:.5f} ("+('%.2f min vs TESS'%((o['tc']-W4['tc_tess'])*1440))+")"
                if kind=='lit': s+=f" depth_scale={o['depth_scale']:.3f}+-{o['depth_scale_err']:.3f} (depth {o['depth_scale']*0.02904:.4f})"
                else: s+=f" depth={o['depth']:.4f}+-{o['depth_err']:.4f} T14={o['t14']*24:.3f}+-{o['t14_err']*24:.3f}h ing={o['ingress']:.3f}+-{o['ingress_err']:.3f}"
                s+=' base: '+','.join('%.4f'%o['c%d'%i] for i in range(order+1))
                print(s)
    import pickle; pickle.dump([{k:v for k,v in o.items()} for o in rows],open('diag_w4_fits.pkl','wb'))
