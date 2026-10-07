# compare old (per-frame refine) vs new (fixed positions, pass 3) raw PSF fits of one night
import sys, glob, os, pickle, numpy as np, pandas as pd
from scipy.spatial import cKDTree
old_d, new_d, ref_d, cat = sys.argv[1:5]       # old raw dir, new raw dir, new raw_ref dir, a PSF catalogue (RA/DEC per NUMBER)
flag_ids = [int(v) for v in sys.argv[5].split(',')] if len(sys.argv) > 5 else []
stems = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{new_d}/*.pkl'))
def load(d):
    R = [pickle.load(open(f'{d}/{s}.pkl', 'rb'))[0] for s in stems]
    num = np.unique(np.concatenate([r.NUMBER.values for r in R])); idx = {v: i for i, v in enumerate(num)}
    sh = (len(num), len(stems)); fx = np.full(sh, np.nan); fe = fx.copy(); fg = np.zeros(sh, int); dx = np.zeros(sh); dy = np.zeros(sh)
    for j, r in enumerate(R):
        ii = np.array([idx[v] for v in r.NUMBER.values])
        fx[ii, j] = r['flux']; fe[ii, j] = r['ferr']; fg[ii, j] = r['flags']; dx[ii, j] = r['dx']; dy[ii, j] = r['dy']
    return num, fx, fe, fg, dx, dy
def norm(fx, fe, fg):
    good = np.isfinite(fx) & (fx > 0) & ((fg & 252) == 0)
    m = np.where(good, -2.5 * np.log10(np.where(good, fx, 1)), np.nan)
    dm = m - np.nanmedian(m, 1)[:, None]
    snr = np.nanmedian(np.where(good, fx / fe, np.nan), 1)
    br = (snr > 50) & (good.sum(1) >= 0.9 * fx.shape[1])
    zp = np.nanmedian(dm[br], 0)
    d = dm - zp[None, :]
    rms = 1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d, 1)[:, None]), 1)
    return d, rms, snr, good
no, fo, eo, go, dxo, dyo = load(old_d); nn, fn, en, gn, dxn, dyn = load(new_d); nr, fr, er, gr, dxr, dyr = load(ref_d)
assert (no == nn).all() and (no == nr).all()
print('reproducibility: pass-2 raw_ref vs production raw: max |dflux|/ferr =', np.nanmax(np.abs(fr - fo) / eo), ' flags equal:', (gr == go).all(), ' dx equal:', np.allclose(dxr, dxo))
do, ro, so, gdo = norm(fo, eo, go); dn, rn, sn, gdn = norm(fn, en, gn)
nf = fo.shape[1]
full = (gdo.sum(1) == nf) & (gdn.sum(1) == nf)
# switching stars: refined (old dx != 0) in some but not all good frames
refd = (dxo != 0) | (dyo != 0)
nrf = (refd & gdo).sum(1)
sw = full & (nrf >= 2) & (nrf <= nf - 2)
def step(d, m):
    a = np.array([np.nanmedian(d[i, m[i]]) - np.nanmedian(d[i, ~m[i]]) for i in range(len(d))]); return a
st_o = step(do[sw], refd[sw]); st_n = step(dn[sw], refd[sw])
print(f'frames {nf}; stars good in all frames: {full.sum()}; switching (refined in 2..nf-2 frames): {sw.sum()}')
print(f'  refined-vs-unrefined level difference [mag]: old median |step| {np.median(np.abs(st_o)):.4f}, new {np.median(np.abs(st_n)):.4f}; '
      f'|step| > 0.02: old {(np.abs(st_o) > 0.02).sum()}, new {(np.abs(st_n) > 0.02).sum()}; > 0.05: old {(np.abs(st_o) > 0.05).sum()}, new {(np.abs(st_n) > 0.05).sum()}')
print(f'  robust rms of switching stars: old median {np.median(ro[sw]):.4f}, new {np.median(rn[sw]):.4f}')
print('robust rms (median) by night-median SNR, stars good in all frames, old -> new  [n, frac rms worse by >20% / better by >20%]:')
for lo, hi in ((5, 10), (10, 20), (20, 50), (50, 100), (100, 300), (300, 1e9)):
    s = full & (so >= lo) & (so < hi)
    if s.sum() == 0: continue
    q = rn[s] / ro[s]
    print(f'  SNR {lo:>4}-{hi:<6}: n {s.sum():6d}  {np.median(ro[s]):.4f} -> {np.median(rn[s]):.4f}   worse {np.mean(q > 1.2):.3f} better {np.mean(q < 1 / 1.2):.3f}')
print('applied offsets (new dx,dy) [px]: stars with offset', int(((dxn != 0) | (dyn != 0)).any(1).sum()), ' median |off|', np.round(np.nanmedian(np.hypot(dxn, dyn)[((dxn != 0) | (dyn != 0))]), 3))
if flag_ids:
    from relphot.db.connect import connect
    cur = connect().cursor(); cur.execute('select obj_id, ra, dec from relphot.object where obj_id = any(%s)', (flag_ids,)); O = pd.DataFrame(cur.fetchall(), columns=['obj', 'ra', 'dec'])
    C = pd.read_csv(cat, usecols=['NUMBER', 'RA', 'DEC']); d0 = np.cos(np.radians(C.DEC.median()))
    t = cKDTree(np.c_[C.RA * d0, C.DEC] * 3600); dd, ii = t.query(np.c_[O.ra.astype(float) * d0, O.dec.astype(float)] * 3600)
    print('flagged stars: obj NUMBER sep["] nref/nf | step refined-unrefined old -> new [mag] | robust rms old -> new | offset [px]')
    pos = {v: i for i, v in enumerate(no)}
    for k in range(len(O)):
        i = pos[C.NUMBER.values[ii[k]]]; m = refd[i] & gdo[i]
        so_ = np.nanmedian(do[i, m]) - np.nanmedian(do[i, ~m & gdo[i]]) if 0 < m.sum() < gdo[i].sum() else np.nan
        sn_ = np.nanmedian(dn[i, m]) - np.nanmedian(dn[i, ~m & gdn[i]]) if 0 < m.sum() < gdn[i].sum() else np.nan
        print(f'  {O.obj[k]:6d} {no[i]:7d} {dd[k]:.2f} {m.sum():2d}/{nf} | {so_:+.4f} -> {sn_:+.4f} | {ro[i]:.4f} -> {rn[i]:.4f} | {np.hypot(dxn[i], dyn[i]).max():.2f}')
