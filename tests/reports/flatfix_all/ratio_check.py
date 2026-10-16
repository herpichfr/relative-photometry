import sys, numpy as np
from astropy.io import fits
old, new, frame = sys.argv[1:4]
o = fits.getdata(old, 0).astype(np.float64); n = fits.getdata(new, 0).astype(np.float64)
r = o / n
dq = fits.getdata(frame, 'DQ')
for lo, hi in ((0.9, 1.1), (0.8, 1.25), (0.5, 2.0)):
    out = (r < lo) | (r > hi)
    print(f'ratio outside [{lo},{hi}]: {int(out.sum())} px; of them DQ!=0: {int((out & (dq != 0)).sum())}; DQ&191!=0: {int((out & ((dq & 191) != 0)).sum())}')
out = (r < 0.5) | (r > 2)
ys, xs = np.nonzero(out & (dq == 0))
print('unflagged extreme px sample:', list(zip(ys[:10], xs[:10])), 'old', o[ys[:10], xs[:10]].round(3), 'new', n[ys[:10], xs[:10]].round(3))
print('percentiles of r', np.percentile(r, [0.01, 0.1, 1, 50, 99, 99.9, 99.99]).round(4))
