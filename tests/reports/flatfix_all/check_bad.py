import sys, numpy as np
from astropy.io import fits
for p in sys.argv[1:]:
    with fits.open(p) as h:
        names=[x.name for x in h]
        d=h[0].data.astype(np.float32)
        bad=~np.isfinite(d)|(d<=0)
        ys,xs=np.nonzero(bad)
        w=h['WEIGHT'].data if 'WEIGHT' in names else None
        print(p.split('/')[-3], names, 'nan',int((~np.isfinite(d)).sum()),'le0',int((d<=0).sum()),
              'rows',(ys.min(),ys.max()) if len(ys) else None,'cols',(xs.min(),xs.max()) if len(xs) else None,
              'w0', int((w==0).sum()) if w is not None else None, 'w0&bad', int(((w==0)&bad).sum()) if w is not None else None)
        if len(ys): 
            u,c=np.unique(xs,return_counts=True); print('  top cols',list(zip(u[np.argsort(-c)][:8],np.sort(c)[::-1][:8])))
