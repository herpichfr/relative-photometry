import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, json
from models import *
rng=np.random.default_rng(42)
def run(name, pars, tc_model, start, nmc=400, scale=1.0, u=None, variant=''):
    d=F.load(name)
    good=np.isfinite(d['flux'])&np.isfinite(d['err'])&(d['err']>0)&(d['flux']>0)
    t=d['bjd'][good]; e=d['err'][good]; med=np.median(d['flux'][good]); e=e/med
    fl=model_flux(t,pars,tc_model,u)
    r0=F.prod_fit(t,fl,e,*start,force_complete=True)
    out=[]
    for i in range(nmc):
        y=fl+rng.normal(0,1,len(t))*e*scale
        r=F.prod_fit(t,y,e,*start,force_complete=True)
        if r['converged']:
            out.append([r['tc'],r['depth'],r['t14_h'],r['ingress_frac'] if r['ingress_frac'] is not None else np.nan, float(r['t14_lower_limit'])])
    o=np.array(out)
    return r0,o
if __name__=='__main__':
    res={}
    u=ld(W4['teff'],'V')
    r0,o=run('w4',W4,W4['tc_pred'],(2460928.609707318,0.031263106,1.15),nmc=400,scale=math.sqrt(1.3297),u=u)
    print('W4 noise-free',{k:r0[k] for k in('tc','depth','t14_h','ingress_frac')})
    print('W4 MC n=%d: depth %.5f +- %.5f ; T14 %.4f +- %.4f ; ing %.3f +- %.3f (nan %d) ; tc %.6f +- %.6f ; frac lowerlimit %.2f'%(len(o),np.mean(o[:,1]),np.std(o[:,1]),np.mean(o[:,2]),np.std(o[:,2]),np.nanmean(o[:,3]),np.nanstd(o[:,3]),np.isnan(o[:,3]).sum(),np.mean(o[:,0]),np.std(o[:,0]),o[:,4].mean()))
    print('P(T14<=1.584)=%.4f'%np.mean(o[:,2]<=1.5839), 'P(depth>=0.0323)=%.3f'%np.mean(o[:,1]>=0.03232),'P(tc>=ours)=%.4f'%np.mean(o[:,0]>=2460928.609318))
    np.save('mc_w4.npy',o)
