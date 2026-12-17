import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, pickle
from scipy.optimize import least_squares
import diag_w4 as D
from models import *
dr=pickle.load(open('w4_drift.pkl','rb')); dx=dr['dx']; dy=dr['dy']; t=D.t
j=np.argmax(np.abs(np.diff(dx))); tj=0.5*(t[j]+t[j+1]); print('jump between frames: dx %.1f -> %.1f px (dy %.1f -> %.1f) at BJD %.5f = %.3f h after TESS tc'%(dx[j],dx[j+1],dy[j],dy[j+1],tj,(tj-W4['tc_tess'])*24))
pk=np.sort(np.abs(np.diff(dx)))[-5:]; print('top |dx| steps',pk)
u=ld(W4['teff'],'V'); grid=np.linspace(-0.12,0.12,1201); lm=1-model_flux(grid,W4,0.0,u,nsub=3)
post=t>tj
def run(kind,order,mode):
    w=D.window(mode) if mode!='full' else np.ones(len(t),bool)
    tt=t[w]; yy=D.y[w]; ee=D.e[w]; pj=post[w]; tref=tt.mean(); x=tt-tref
    def trap(tc,t14,fr): return D.trap(x,tc,t14,fr)
    def poly(c): return sum(ci*x**i for i,ci in enumerate(c))
    if kind=='lit':
        x0=np.r_[TC:=W4['tc_tess']-tref,1.0,1.0,0.0,[0.0]*(order)][:4+order]
    # build param vectors
    if kind=='lit':
        x0=np.r_[W4['tc_tess']-tref,1.0,1.0,0.0,[0.0]*order]; lo=np.r_[-.1,0,.1,-.3,[-1]*order]; hi=np.r_[.1,5,10,.3,[1]*order]
        def mod(p): return (poly(p[2:2+1]+list(p[4:]) if False else [p[2]]+([ ] if order==0 else []))*0+ (p[2]+ (p[4]*x if order>=1 else 0) + (p[5]*x**2 if order>=2 else 0) + p[3]*pj))*(1-p[1]*np.interp(x-p[0],grid-0,lm,left=0,right=0))
    else:
        x0=np.r_[W4['tc_tess']-tref,0.03,2/24,0.2,1.0,0.0,[0.0]*order]; lo=np.r_[-.1,1e-4,.3/24,0,.1,-.3,[-1]*order]; hi=np.r_[.1,.5,.25,.5,10,.3,[1]*order]
        def mod(p): return (p[4]+p[5]*pj+(p[6]*x if order>=1 else 0)+(p[7]*x**2 if order>=2 else 0))*(1-p[1]*trap(p[0],p[2],p[3]))
    res=lambda p:(yy-mod(p))/ee
    best=None
    for s in range(12):
        rng=np.random.default_rng(s); p0=x0.copy()
        if s>0:
            p0[0]+=rng.normal(0,.02)
            if kind=='trap': p0[2]=rng.uniform(.04,.1); p0[3]=rng.uniform(.05,.45); p0[1]=rng.uniform(.015,.04)
        p0=np.clip(p0,lo+1e-9,hi-1e-9)
        r=least_squares(res,p0,bounds=(lo,hi),x_scale=np.maximum(np.abs(p0),.01))
        if best is None or r.cost<best.cost: best=r
    r=best; chi2=2*r.cost; n=len(yy); k=len(r.x); chir=chi2/(n-k); cov=np.linalg.pinv(r.jac.T@r.jac)*max(1,chir); er=np.sqrt(np.abs(np.diag(cov)))
    return dict(kind=kind,order=order,mode=mode,n=n,k=k,chi2=chi2,chi2r=chir,bic=chi2+k*math.log(n),p=r.x,err=er,tref=tref)
rows=[]
for mode in ('prod','full'):
    for kind in ('lit','trap'):
        for order in (0,1):
            o=run(kind,order,mode); p=o['p']; er=o['err']; tc=o['tref']+p[0]
            if kind=='lit': s='depth_scale %.3f+-%.3f step %.4f+-%.4f'%(p[1],er[1],p[3],er[3])
            else: s='depth %.4f+-%.4f T14 %.3f+-%.3f h ing %.3f+-%.3f step %.4f+-%.4f'%(p[1],er[1],p[2]*24,er[2]*24,p[3],er[3],p[5],er[5])
            print('%-5s %-4s poly%d +step: n=%d k=%d chi2=%.1f chi2r=%.3f BIC=%.1f tc=%.6f+-%.5f (%.2f min vs TESS) %s'%(mode,kind,order,o['n'],o['k'],o['chi2'],o['chi2r'],o['bic'],tc,er[0],(tc-W4['tc_tess'])*1440,s))
            rows.append(dict(mode=mode,kind=kind,order=order,n=o['n'],k=o['k'],chi2=o['chi2'],chi2r=o['chi2r'],bic=o['bic'],tc=tc,tc_err=er[0],p=list(p),err=list(er)))
pickle.dump(dict(rows=rows,tj=tj),open('diag_w4_step.pkl','wb'))
