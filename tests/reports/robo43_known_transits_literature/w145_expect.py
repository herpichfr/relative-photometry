import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math
import mc_expect as M
from models import *
START=(2460930.64353,None,0.801)
u=ld(W145['teff'],'R'); print('W145 R-band LD (Claret+2011 ATLAS LSM, Teff 4900, logg 4.5, Z=0): u1=%.4f u2=%.4f'%u)
out={}
for lab,v in W145_VARIANTS.items():
    pars=dict(W145); pars.update(v)
    b=pars['aR']*math.cos(math.radians(pars['inc']))
    t14,t23=F.contacts(pars['P'],pars['k'],pars['aR'],b)
    tt=np.linspace(-0.05,0.05,2001); f=model_flux(tt,pars,0.0,u,nsub=3)
    r0,o=M.run('w145',pars,W145['tc_pred'],START,nmc=300,scale=math.sqrt(1.0947),u=u)
    print(lab); print('  k=%.4f aR=%.3f b=%.3f T14(model)=%.4f h  T23=%s  model max depth %.5f (k^2=%.5f)'%(pars['k'],pars['aR'],b,t14*24,t23,1-f.min(),pars['k']**2))
    print('  expected trapezoid noise-free: tc %.6f depth %.5f T14 %.4f h ing %.3f'%(r0['tc'],r0['depth'],r0['t14_h'],r0['ingress_frac'] if r0['ingress_frac'] is not None else float('nan')))
    print('  MC n=%d: depth %.5f +- %.5f ; T14 %.4f +- %.4f ; ing %.3f +- %.3f ; tc %.6f +- %.6f'%(len(o),np.mean(o[:,1]),np.std(o[:,1]),np.mean(o[:,2]),np.std(o[:,2]),np.nanmean(o[:,3]),np.nanstd(o[:,3]),np.mean(o[:,0]),np.std(o[:,0])))
    print('  P(depth>=0.00974)=%.3f P(T14<=0.8866)=%.3f'%(np.mean(o[:,1]>=0.009739),np.mean(o[:,2]<=0.8866)))
