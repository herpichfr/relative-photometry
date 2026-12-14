"""sanitize_master.py NEW OLD OUT -- copy of the new master with its non-finite / <=0 pixels (dead spots the new twilight
builder leaves at <=0) set to the OLD master value, so the ratio repair keeps DQ unchanged there (ratio 1)."""
import sys, numpy as np
from astropy.io import fits
new, old, out = sys.argv[1:4]
o = fits.getdata(old, 0).astype(np.float32)
with fits.open(new) as h:
    d = h[0].data.astype(np.float32)
    bad = ~np.isfinite(d) | (d <= 0)
    if not (np.isfinite(o[bad]).all() and (o[bad] > 0).all()):
        sys.exit('old master is also bad at some of these pixels')
    d[bad] = o[bad]
    h[0].data = d
    h[0].header['FLATSANI'] = (int(bad.sum()), 'px <=0/non-finite set to the pre-fix master value')
    h[0].header.add_history(f'repair: {int(bad.sum())} px <=0/non-finite set to the pre-fix master value ({old.split("/")[-1]})')
    h.writeto(out, overwrite=False)
print(f'{out}: {int(bad.sum())} px replaced')
