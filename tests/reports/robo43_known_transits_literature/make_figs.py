import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, pickle, math, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import diag_w4 as D
from models import *
import fitlib as F
def binned(x,y,w=0.1):
    e=np.arange(x.min(),x.max()+w,w); i=np.digitize(x,e); xb=[];yb=[];sb=[]
    for k in range(1,len(e)):
        m=i==k
        if m.sum()>=4: xb.append(x[m].mean()); yb.append(np.mean(y[m])); sb.append(np.std(y[m])/math.sqrt(m.sum()))
    return np.array(xb),np.array(yb),np.array(sb)
# ---- WASP-4
fits=pickle.load(open('diag_w4_fits.pkl','rb'))
def pick(mode,kind,order): return [f for f in fits if f['mode']==mode and f['kind']==kind and f['order']==order][0]
tc0=W4['tc_tess']; u=ld(W4['teff'],'V')
fig,ax=plt.subplots(3,1,figsize=(9,9),sharex=True,gridspec_kw=dict(height_ratios=[3,1.3,1.3]))
x=(D.t-tc0)*24; ax[0].plot(x,D.y,'.',ms=2.5,color='0.75'); xb,yb,sb=binned(x,D.y,0.1); ax[0].errorbar(xb,yb,sb,fmt='o',ms=3,color='k',label='6-min bins')
tt=np.linspace(D.t.min(),D.t.max(),1500)
fa=pick('prod','trap',0); fb_=pick('prod','lit',1); fc=pick('prod','trap',1)
# production trapezoid: tc, depth, t14, ing, c0
p=fa; ax[0].plot((tt-tc0)*24,p['c0']*(1-p['depth']*D.trap(tt,p['tc'],p['t14'],p['ingress'])),'r-',label='production: trapezoid + constant')
xx=(tt-D.t[np.abs(D.t-D.TCDET)<=2.15/24].mean())
tref=D.t[np.abs(D.t-D.TCDET)<=2.15/24].mean()
grid=np.linspace(-0.12,0.12,1201); lm=1-model_flux(grid,W4,0.0,u,nsub=3)
p=fb_; ax[0].plot((tt-tc0)*24,(p['c0']+p['c1']*(tt-tref))*(1-p['depth_scale']*np.interp(tt-p['tc'],grid,lm,left=0,right=0)),'b-',label='literature shape (free tc, depth) + linear')
p=fc; ax[0].plot((tt-tc0)*24,(p['c0']+p['c1']*(tt-tref))*(1-p['depth']*D.trap(tt,p['tc'],p['t14'],p['ingress'])),'g-',label='free trapezoid + linear')
ax[0].plot((tt-tc0)*24,1-(1-model_flux(tt,W4,tc0,u,nsub=1))*1.0,'--',color='orange',label='literature model (TESS S96 tc, no baseline)')
ax[0].set_ylim(0.93,1.06); ax[0].legend(fontsize=7,loc='lower right'); ax[0].set_ylabel('relative flux (night median)'); ax[0].set_title('WASP-4 b, ROBO43 20250909 (V), x = hours from TESS S96 mid-transit')
import pandas as pd
j=pd.read_csv('w4_lc_frames.csv').set_index('fi').loc[D.fi]
ax[1].plot(x,j.am.values,'.',ms=3); ax[1].set_ylabel('airmass')
dr=pickle.load(open('w4_drift.pkl','rb')); ax[2].plot(x,dr['dx'],'.',ms=3,label='dx'); ax[2].plot(x,dr['dy'],'.',ms=3,label='dy'); ax[2].legend(fontsize=7); ax[2].set_ylabel('target drift (px)'); ax[2].set_xlabel('hours from TESS S96 mid-transit')
for a in ax: a.axvline(-1.083,color='c',lw=.6); a.axvline(1.083,color='c',lw=.6)
plt.tight_layout(); plt.savefig('fig_wasp4b.png',dpi=90); plt.close()
# ---- WASP-145
d=F.load('w145'); g=np.isfinite(d['flux']); t=d['bjd'][g]; y=d['flux'][g]/np.median(d['flux'][g])
dB=pickle.load(open('w145B_data.pkl','rb')); tb=dB['bjd']; yb_=dB['flux']/np.median(dB['flux'])
tc0=2460930.64416; x=(t-tc0)*24
fig,ax=plt.subplots(2,1,figsize=(9,6.5),sharex=True)
ax[0].plot(x,y,'.',ms=3,color='0.75'); xb,yb,sb=binned(x,y,0.1); ax[0].errorbar(xb,yb,sb,fmt='o',ms=3,color='k')
r=F.prod_fit(d['bjd'],d['flux'],d['err'],2460930.64353,None,0.801,force_complete=True)
tt=np.linspace(t.min(),t.max(),1500)
base=np.median(y[np.abs(t-r['tc'])>0.5*r['t14_h']/24])
ax[0].plot((tt-tc0)*24,base*(1-r['depth']*D.trap(tt,r['tc'],r['t14_h']/24,r['ingress_frac'])),'r-',label='ours: trapezoid (production)')
u=ld(W145['teff'],'R'); ls=0
for lab,v,c in (('Kokori 2023 geometry','Kokori2023 (k=0.108, a/R=8.09, i=83.3)','b'),('Hellier 2019 medians','Hellier2019 medians (k=sqrt(0.0116), b=0.97, i=83.3 -> a/R=b/cos i)','g')):
    pars=dict(W145); pars.update(W145_VARIANTS[v]); ax[0].plot((tt-tc0)*24,base*model_flux(tt,pars,tc0,u,nsub=1),c+'--',label='literature model, '+lab)
ax[0].set_ylim(0.975,1.02); ax[0].legend(fontsize=7,loc='lower right'); ax[0].set_ylabel('A: relative flux'); ax[0].set_title('WASP-145 A b, ROBO43 20250911 (R), x = hours from Ivshina & Winn 2022 predicted mid-transit')
xb_=(tb-tc0)*24; ax[1].plot(xb_,yb_,'.',ms=3,color='0.75'); xb2,yb2,sb2=binned(xb_,yb_,0.1); ax[1].errorbar(xb2,yb2,sb2,fmt='o',ms=3,color='k'); ax[1].set_ylim(0.97,1.03)
ax[1].set_ylabel('B (obj 2760): relative flux'); ax[1].set_xlabel('hours from predicted mid-transit')
for a in ax: a.axvline(-0.488,color='c',lw=.6); a.axvline(0.488,color='c',lw=.6)
plt.tight_layout(); plt.savefig('fig_wasp145b.png',dpi=90); plt.close()
print('ok')
