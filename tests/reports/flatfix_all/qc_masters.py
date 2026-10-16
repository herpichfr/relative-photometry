"""QC compact-peak count of on-disk master flats (robo43 flat_star_qc)."""
import hashlib, sys
import numpy as np
from astropy.io import fits
from robo43.calib.twilight import flat_star_qc

for path in sys.argv[1:]:
    with fits.open(path, memmap=False) as hdul:
        hdu = next(h for h in hdul if h.data is not None and h.data.ndim == 2)
        m = hdu.data.astype(np.float32)
    h, w = m.shape
    c = m[h // 4:3 * h // 4, w // 4:3 * w // 4]
    m = m / np.nanmedian(c)
    q = flat_star_qc(m)
    sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()[:8]
    print(f"{path}\tsha={sha}\tpeaks={q.n_peaks}\tper_mpx={q.n_peaks / (h * w / 1e6):.1f}\text={q.n_extended}\tmax={q.max_ratio:.3f}", flush=True)
