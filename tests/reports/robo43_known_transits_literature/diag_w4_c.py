import sys; sys.path.insert(0,'/ssdsto1/data/mnt/wasp_lit')
import numpy as np, math, pickle, pandas as pd, json
from scipy import stats
import fitlib as F
import diag_w4 as D
from models import *
z=np.load('/mnt/sto01/ROBO43/reduced/20250909/relphot/night.npz',allow_pickle=True)
ra,dec=z['ra'],z['dec']; tra,tdec=353.56274,-42.062054
sep=np.hypot((ra-tra)*np.cos(np.radians(tdec)),dec-tdec)*3600; j=int(np.argmin(sep)); print('target row',j,'sep arcsec %.2f'%sep[j], 'mean pix x,y',z['x'][j],z['y'][j])
fx,fy=z['frame_x'][j],z['frame_y'][j]; bg=z['background'][j]; fw=z['fwhm'][j]; fl=z['flags'][j]
fi=D.fi  # frame index of LC points used
print('frames in LC',len(fi))
am=pd.read_csv('w4_lc_frames.csv').set_index('fi').loc[fi,'am'].values
print('target x range',np.nanmin(fx),np.nanmax(fx),' y range',np.nanmin(fy),np.nanmax(fy))
dx=fx[fi]-np.nanmedian(fx[fi]); dy=fy[fi]-np.nanmedian(fy[fi])
def corr(res,w,label):
    out={}
    for nm,arr in (('airmass',am),('fwhm',fw[fi]),('x',dx),('y',dy),('sky',bg[fi]),('time',D.t-D.t.mean())):
        a=arr[w]; ok=np.isfinite(a)&(np.abs(a)<1e6)
        if nm=='fwhm': ok&=a>0.5
        r,p=stats.pearsonr(a[ok],res[w][ok]); 
        # bin to 15-min to be robust: 
        out[nm]=(r,p,ok.sum())
    print(label,' '.join('%s r=%+.2f(p=%.1e)'%(k,v[0],v[1]) for k,v in out.items()))
    return out
cors={}
for (mode,kind,order) in (('prod','trap',0),('prod','lit',1),('prod','trap',1)):
    o=D.fit(kind,order,mode)
    w=D.window(mode)
    res=np.full(len(D.t),np.nan); res[w]=(o['yy']-o['model'])
    cors[(mode,kind,order)]=corr(res,w,'%s %s poly%d residuals:'%(mode,kind,order))
# drift summary
print('drift span: x %.0f px y %.0f px over night'%(np.nanmax(fx[fi])-np.nanmin(fx[fi]),np.nanmax(fy[fi])-np.nanmin(fy[fi])))
# fraction of frames cut near ingress: frames table kept flags vs time
fr=pd.DataFrame(d:=F.load('w4')['frames'],columns=['fi','bjd','exp','am','fwhm','nsrc','kept','fn'])
inlc=fr.fi.isin(D.fi); fr['inlc']=inlc
x=(fr.bjd-W4['tc_pred'])*24
for lo,hi in ((-2.4,-1.5),(-1.5,-1.0),(-1.0,-0.5),(-0.5,0),(0,0.5),(0.5,1.0),(1.0,1.5),(1.5,3.1)):
    m=(x>=lo)&(x<hi); print('t-tc in [%.1f,%.1f) h: frames %d, in LC %d (%.0f%%)'%(lo,hi,m.sum(),inlc[m].sum(),100*inlc[m].mean()))
pickle.dump(dict(dx=dx,dy=dy,am=am),open('w4_drift.pkl','wb'))
