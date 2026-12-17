import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, json, pickle
import mc_expect as M
from models import *
import fitlib as F
N={}
# ---------- ours (transit_shape rows, DB) ----------
ours4=dict(tc=2460928.609318232,tc_err=0.0017589482622660964,depth=0.032324184,depth_err=0.0026886498,t14=1.583862,t14_err=0.13123856,ing=0.27469692,ing_err=0.06426244,chi2r=1.3297431,n=373)
ours145=dict(tc=2460930.6429937663,tc_err=0.0008366375014326956,depth=0.009739392,depth_err=0.00096383225,t14=0.8866432,t14_err=0.08454471,ing=0.36529377,ing_err=0.061683774,chi2r=1.094715,n=300)
N['ours4']=ours4; N['ours145']=ours145
# ---------- WASP-4 expected trapezoid ----------
u4=ld(W4['teff'],'V'); N['u4']=u4
S4=(2460928.609707318,0.031263106,1.15)
r0,o=M.run('w4',W4,W4['tc_pred'],S4,nmc=400,scale=math.sqrt(1.3297),u=u4)
N['exp4']=dict(tc=r0['tc'],depth=r0['depth'],t14=r0['t14_h'],ing=r0['ingress_frac'])
N['mc4']=dict(n=len(o),depth_mean=float(np.mean(o[:,1])),depth_sd=float(np.std(o[:,1])),t14_mean=float(np.mean(o[:,2])),t14_sd=float(np.std(o[:,2])),ing_mean=float(np.mean(o[:,3])),ing_sd=float(np.std(o[:,3])),tc_sd=float(np.std(o[:,0])),
  p_t14=float(np.mean(o[:,2]<=ours4['t14'])),p_depth=float(np.mean(o[:,1]>=ours4['depth'])),p_tc=float(np.mean(o[:,0]>=ours4['tc'])))
# LD sensitivity for W4: Basturk TESS-band u1,u2
r1,_=M.run('w4',W4,W4['tc_pred'],S4,nmc=0 if False else 2,scale=1.0,u=(0.343,0.253))
N['exp4_tessLD']=dict(depth=r1['depth'],t14=r1['t14_h'],ing=r1['ingress_frac'])
# model at our tc (shape only)
r2,_=M.run('w4',W4,ours4['tc'],S4,nmc=2,scale=1.0,u=u4); N['exp4_atourtc']=dict(depth=r2['depth'],t14=r2['t14_h'],ing=r2['ingress_frac'])
t14m,t23m=F.contacts(W4['P'],W4['k'],W4['aR'],W4['b']); tt=np.linspace(-0.06,0.06,2401); f=model_flux(tt,W4,0.0,u4)
N['model4']=dict(t14_h=t14m*24,t23_h=t23m*24,t12_over_t14=(t14m-t23m)/2/t14m,peak=float(1-f.min()),b=W4['b'])
# ---------- WASP-145 ----------
u145=ld(W145['teff'],'R'); N['u145']=u145
S145=(2460930.64353,None,0.801)
N['exp145']={}
for lab,v in W145_VARIANTS.items():
    pars=dict(W145); pars.update(v)
    r0,o=M.run('w145',pars,W145['tc_pred'],S145,nmc=300,scale=math.sqrt(1.0947),u=u145)
    b=pars['aR']*math.cos(math.radians(pars['inc'])); t14m,t23m=F.contacts(pars['P'],pars['k'],pars['aR'],b)
    tt=np.linspace(-0.05,0.05,2001); f=model_flux(tt,pars,0.0,u145,nsub=3)
    N['exp145'][lab]=dict(k=pars['k'],aR=pars['aR'],b=b,t14_model=t14m*24,peak=float(1-f.min()),tc=r0['tc'],depth=r0['depth'],t14=r0['t14_h'],ing=r0['ingress_frac'],
        mc=dict(n=len(o),depth_sd=float(np.std(o[:,1])),t14_sd=float(np.std(o[:,2])),ing_sd=float(np.std(o[:,3])),tc_sd=float(np.std(o[:,0])),depth_mean=float(np.mean(o[:,1])),t14_mean=float(np.mean(o[:,2]))))
json.dump(N,open('numbers.json','w'),indent=1,default=float)
print(json.dumps(N,indent=1,default=float))
