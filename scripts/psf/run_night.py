# ruff: noqa
"""usage: python run_night.py <TEL> <night> <nproc> [pass1_step=7] [max_frames]

Per frame: SExtractor + PSFEx (psf_work/psfex/<stem>.psf), then the forced PSF fit.
Pass 1 (every pass1_step-th frame): fit with companion search (psfphot.PEEL) and per-frame detection nuisance sources; the sources found
(companions added from the residual image + unmatched per-frame detections) are converted to sky coordinates, clustered across the
pass-1 frames and kept when present in >= 50% of them and not within 1.4" of a master source -> psf_work/static_extras.csv.
Pass 2 (all frames): fit with that static extra-source list (same sources in every frame, positions via the frame WCS), no per-frame
companion search, per-frame centroid refinement of bright isolated stars -> psf_work/raw_ref/<stem>.pkl.  (A per-frame companion search
made the source model differ from frame to frame and produced spurious dips in faint light curves.)
Position offsets: per master star (NUMBER), the median sky offset of its pass-2 refined position from the catalogue position over the
frames where it was refined (>= OFF_NMIN frames) -> psf_work/pos_offsets.csv (NUMBER, n_ref, dxi, deta; arcsec, xi = dRA cos(Dec)).
Pass 3 (all frames): as pass 2, but every star at its catalogue position + its fixed offset (through each frame's WCS) and no per-frame
refinement -> psf_work/raw/<stem>.pkl (dx, dy = the applied offset in px).  (The refinement gates depend on the seeing, so a star with a
~1 px master-position error switched between refined and unrefined frames: two-step light curves, tests/reports/twostep_psf_REPORT.md.)
The pass-3 fit half-size is the same for every frame of the night (night_hs(); PSF_HS_K=0 restores the per-frame ceil(2.2 FWHM) of psfphot.fit_frame): a
half-size that stepped between 7, 8 and 9 px with the seeing changed the stamp, the fitted neighbours and the sky plane from frame to frame, and the
star-specific fluxes followed it.

Environment: PSF_OUT (required) output dir; PSF_PROD (default /mnt/sto01/<TEL>/reduced/<night>) night dir holding <stem>_proc.fits;
PSF_FORCED (default $PSF_PROD/forced) forced catalogues + forced_reference.csv; PSF_CATDIR (default $PSF_PROD) <stem>_proc_catalog.csv.
Exit 0 and a final RUN_NIGHT_OK line only if every frame was fitted; otherwise FRAME_ERRORS / FRAME_COUNT_MISMATCH and exit 1."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')    # one BLAS thread per fork worker (results identical to multi-threaded)
os.environ.setdefault('TMPDIR', '/ssdsto1/data/mnt')
import sys, time, subprocess, json, glob, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import multiprocessing as mp
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import psfphot
CODE = os.path.dirname(os.path.abspath(__file__))
CFG = {'ROBO43': dict(scale=0.5282, satur=40000), 'T80S': dict(scale=0.5545, satur=52000)}
tel, night, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3])
step1 = int(sys.argv[4]) if len(sys.argv) > 4 else 7
maxf = int(sys.argv[5]) if len(sys.argv) > 5 else None
PROD = os.environ.get('PSF_PROD', f'/mnt/sto01/{tel}/reduced/{night}')
N = os.environ.get('PSF_OUT')
if not N:
    print('run_night.py: environment variable PSF_OUT (output directory) is required', file=sys.stderr)
    sys.exit(2)
FORCED = os.environ.get('PSF_FORCED', f'{PROD}/forced')
CATDIR = os.environ.get('PSF_CATDIR', PROD)
W = f'{N}/psf_work'
for d in ('psfex', 'raw_ref', 'raw', 'log', 'pass1'):
    os.makedirs(f'{W}/{d}', exist_ok=True)
STATIC = None
POSOFF = None      # pass 3: DataFrame indexed by NUMBER with the fixed sky offsets dxi, deta (arcsec)
OFF_NMIN = 3       # a star gets a fixed offset when it was refined in at least this many pass-2 frames
HS_K = float(os.environ.get('PSF_HS_K', '2.0'))   # pass 3: night-constant fit half-size = ceil(HS_K * median PSFEx FWHM) (see night_hs); 0 = per-frame default
HS_NIGHT = None    # pass 3: that half-size [px] (None = per-frame default of psfphot.fit_frame)

def frame_offsets(stem):
    """pixel offsets (n,2) of the forced-catalogue rows of `stem`: the fixed sky offsets POSOFF through the frame WCS (0 for stars without one)"""
    F = pd.read_csv(f'{FORCED}/{stem}_proc_forced_catalog.csv', usecols=['NUMBER', 'X_IMAGE', 'Y_IMAGE'])
    off = np.zeros((len(F), 2))
    if POSOFF is None or not len(POSOFF): return off
    has = F['NUMBER'].map(POSOFF['dxi']).notna().values & np.isfinite(F['X_IMAGE'].values) & np.isfinite(F['Y_IMAGE'].values)
    sel = np.nonzero(has)[0]
    if not len(sel): return off
    w = WCS(fits.getheader(f'{PROD}/{stem}_proc.fits', 0), relax=True)
    x0 = F['X_IMAGE'].values[sel]; y0 = F['Y_IMAGE'].values[sel]; num = F['NUMBER'].values[sel]
    ra0, dec0 = w.all_pix2world(x0, y0, 1)
    ra1 = ra0 + POSOFF['dxi'].reindex(num).values / 3600.0 / np.cos(np.radians(dec0))
    dec1 = dec0 + POSOFF['deta'].reindex(num).values / 3600.0
    x1, y1 = w.all_world2pix(ra1, dec1, 1, quiet=True)
    d = np.c_[x1 - x0, y1 - y0]
    d[~np.isfinite(d).all(1)] = 0.0
    off[sel] = d
    return off

def dump_atomic(obj, path):
    with open(path + '.tmp', 'wb') as fh:
        pickle.dump(obj, fh)
    os.replace(path + '.tmp', path)

def psf_usable(psfp):
    """a PSFEx model is usable only if it accepted stars and has PSF_SAMP=1 (psfphot.PSF requirement); empty models have ACCEPTED=0, PSF_SAMP=0"""
    try:
        h = fits.getheader(psfp, 1)
        return int(h.get('ACCEPTED', 0)) > 0 and abs(float(h.get('PSF_SAMP', 0.0)) - 1.0) < 1e-6
    except Exception:
        return False

def night_hs(stems):
    """pass-3 fit half-size [px], one value for every frame of the night: max(ceil(HS_K * median PSFEx FWHM), ceil(1.6 * max PSFEx FWHM)) clamped to 6..17;
    None (per-frame ceil(2.2 FWHM)) when HS_K <= 0 or no frame has a usable PSF model"""
    if HS_K <= 0: return None
    fw = [float(fits.getheader(p, 1)['PSF_FWHM']) for p in (f'{W}/psfex/{s}.psf' for s in stems) if os.path.exists(p) and psf_usable(p)]
    if not fw: return None
    return int(min(17, max(6, np.ceil(HS_K * np.median(fw)), np.ceil(1.6 * np.max(fw)))))

def make_psf(stem):
    cfg = CFG[tel]; psfp = f'{W}/psfex/{stem}.psf'
    if os.path.exists(psfp): return (psfp if psf_usable(psfp) else None), 0.0, 0.0, None
    f = f'{PROD}/{stem}_proc.fits'
    t0 = time.time()
    ldac = f'{W}/psfex/{stem}.ldac'
    subprocess.run(['source-extractor', f + '[0]', '-c', f'{CODE}/psf.sex', '-PARAMETERS_NAME', f'{CODE}/psf.param',
                    '-FILTER_NAME', f'{CODE}/default.conv', '-CATALOG_NAME', ldac, '-PIXEL_SCALE', str(cfg['scale']),
                    '-SATUR_LEVEL', str(cfg['satur'])], capture_output=True, cwd=f'{W}/psfex')
    t1 = time.time(); used = None
    for sn in (250, 400, 800):
        try:
            subprocess.run(['psfex', ldac, '-c', f'{CODE}/psfex.conf', '-PSF_DIR', f'{W}/psfex', '-SAMPLE_MINSN', str(sn)],
                           capture_output=True, timeout=120, cwd=f'{W}/psfex')
        except subprocess.TimeoutExpired:
            pass
        if os.path.exists(psfp) and os.path.getsize(psfp) > 0 and psf_usable(psfp):
            used = sn; break
    if os.path.exists(ldac): os.remove(ldac)
    return (psfp if used else None), t1 - t0, time.time() - t1, used

def work(args):
    stem, passno = args
    t0 = time.time()
    try:
        psfp, tse, tpx, sn = make_psf(stem)
        if psfp is not None and not os.path.exists(psfp): psfp = None
        kw = dict()
        if passno == 1:
            psfphot.ISO_REF = 1.5
            kw = dict(peel=True, use_det=True)
        else:   # passes 2 and 3
            psfphot.ISO_REF = 0.8
            if STATIC is not None and len(STATIC):
                w = WCS(fits.getheader(f'{PROD}/{stem}_proc.fits', 0), relax=True)
                x, y = w.all_world2pix(STATIC['ra'].values, STATIC['dec'].values, 1)
                xy = np.c_[x - 1.0, y - 1.0]
            else:
                xy = np.zeros((0, 2))
            kw = dict(peel=False, use_det=False, extra_xy=xy)
            if passno == 3:
                off = frame_offsets(stem)
                kw.update(xy_off=off, refine=False, h_override=HS_NIGHT)
        out, info = psfphot.fit_frame(f'{PROD}/{stem}_proc.fits', f'{FORCED}/{stem}_proc_forced_catalog.csv',
                                      f'{CATDIR}/{stem}_proc_catalog.csv', psfp, CFG[tel]['scale'], **kw)
        info.update(stem=stem, t_sex=tse, t_psfex=tpx, minsn=sn, ttotal=time.time() - t0, passno=passno)
        if passno == 1:
            dump_atomic((out, info), f'{W}/pass1/{stem}.pkl')
            info = {k: v for k, v in info.items() if k not in ('peel_xy', 'nuis_det_xy')}
        else:
            info = dict(info); info.pop('peel_xy', None); info.pop('nuis_det_xy', None)
            if passno == 3:
                out['dx'] = out['dx'].values + off[:, 0]; out['dy'] = out['dy'].values + off[:, 1]
                info['n_offset'] = int((off != 0).any(1).sum())
            dump_atomic((out, info), f'{W}/{"raw_ref" if passno == 2 else "raw"}/{stem}.pkl')
        return stem, info
    except Exception:
        import traceback
        return stem, dict(error=traceback.format_exc(), stem=stem, ttotal=time.time() - t0)

def build_static(p1stems):
    """cluster the pass-1 extra sources (peeled companions + unmatched per-frame detections) in sky coordinates"""
    allra, alldec, allf, allk = [], [], [], []
    usable, skipped = [], []
    for s in p1stems:
        pk = f'{W}/pass1/{s}.pkl'
        if not os.path.exists(pk):
            skipped.append((s, 'no pass-1 pickle')); continue
        out, info = pickle.load(open(pk, 'rb'))
        if 'peel_xy' not in info:
            skipped.append((s, 'no peel_xy (frame_fail/error)')); continue
        usable.append((s, info))
    for s, why in skipped:
        print(f'build_static: skipping pass-1 frame {s}: {why}', flush=True)
    if not usable:
        raise RuntimeError(f'build_static: no usable pass-1 frame ({len(skipped)} skipped)')
    p1stems = [s for s, _ in usable]
    for j, (s, info) in enumerate(usable):
        w = WCS(fits.getheader(f'{PROD}/{s}_proc.fits', 0), relax=True)
        for kind, arr in ((0, info['peel_xy'][:, :2]), (1, info['nuis_det_xy'])):
            if len(arr):
                ra, dec = w.all_pix2world(arr[:, 0] + 1.0, arr[:, 1] + 1.0, 1)
                allra.append(ra); alldec.append(dec); allf.append(np.full(len(ra), j)); allk.append(np.full(len(ra), kind))
    ra = np.concatenate(allra); dec = np.concatenate(alldec); fr = np.concatenate(allf); kd = np.concatenate(allk)
    ra0, dec0 = np.median(ra), np.median(dec)
    P = np.c_[(ra - ra0) * np.cos(np.radians(dec0)) * 3600.0, (dec - dec0) * 3600.0]
    t = cKDTree(P); pairs = t.query_pairs(0.5, output_type='ndarray')
    n = len(P)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    nc, lab = connected_components(g, directed=False)
    nfr = np.zeros(nc, int); 
    df = pd.DataFrame({'lab': lab, 'fr': fr, 'ra': ra, 'dec': dec, 'kd': kd})
    agg = df.groupby('lab').agg(nfr=('fr', 'nunique'), ra=('ra', 'median'), dec=('dec', 'median'), npeel=('kd', lambda v: int((v == 0).sum())), n=('kd', 'size'))
    keep = agg[agg.nfr >= int(np.ceil(0.5 * len(p1stems)))].copy()
    # drop sources coinciding with a master source (<= 1.4")
    M = pd.read_csv(f'{FORCED}/forced_reference.csv')
    tm = cKDTree(np.c_[(M.RA - ra0) * np.cos(np.radians(dec0)) * 3600.0, (M.DEC - dec0) * 3600.0])
    d, _ = tm.query(np.c_[(keep.ra - ra0) * np.cos(np.radians(dec0)) * 3600.0, (keep.dec - dec0) * 3600.0])
    keep['sep_master'] = d
    keep = keep[keep.sep_master > 1.4].reset_index(drop=True)
    keep.to_csv(f'{W}/static_extras.csv', index=False)
    print(f'static extra sources: {len(agg)} clusters from pass-1 sources, {int((agg.nfr >= np.ceil(0.5*len(p1stems))).sum())} in >=50% of {len(p1stems)} frames, {len(keep)} kept after removing master duplicates (<=1.4")', flush=True)
    return keep

def build_offsets(stems):
    """per master star: median sky offset (arcsec; xi = dRA cos(Dec), eta = dDec) of its pass-2 refined position over the frames where it
    was refined; stars refined in fewer than OFF_NMIN frames get none"""
    parts = []
    for s in stems:
        out, info = pickle.load(open(f'{W}/raw_ref/{s}.pkl', 'rb'))
        F = pd.read_csv(f'{FORCED}/{s}_proc_forced_catalog.csv', usecols=['NUMBER', 'X_IMAGE', 'Y_IMAGE'])
        if len(F) != len(out) or not (F['NUMBER'].values == out['NUMBER'].values).all():
            raise RuntimeError(f'build_offsets: {s}: pass-2 rows do not match the forced catalogue')
        dx = out['dx'].values; dy = out['dy'].values; x0 = F['X_IMAGE'].values; y0 = F['Y_IMAGE'].values
        sel = (np.isfinite(dx) & np.isfinite(dy) & ((dx != 0) | (dy != 0)) & np.isfinite(x0) & np.isfinite(y0)
               & ((out['flags'].values & (psfphot.F_FAIL | psfphot.F_NONPOS)) == 0))
        if not sel.any(): continue
        w = WCS(fits.getheader(f'{PROD}/{s}_proc.fits', 0), relax=True)
        ra0, dec0 = w.all_pix2world(x0[sel], y0[sel], 1); ra1, dec1 = w.all_pix2world(x0[sel] + dx[sel], y0[sel] + dy[sel], 1)
        dra = (ra1 - ra0 + 180.0) % 360.0 - 180.0
        parts.append(pd.DataFrame({'NUMBER': F['NUMBER'].values[sel], 'dxi': dra * np.cos(np.radians(dec0)) * 3600.0, 'deta': (dec1 - dec0) * 3600.0}))
    if parts:
        a = pd.concat(parts, ignore_index=True)
        po = a.groupby('NUMBER').agg(n_ref=('dxi', 'size'), dxi=('dxi', 'median'), deta=('deta', 'median')).reset_index()
        po = po[po.n_ref >= OFF_NMIN].reset_index(drop=True)
    else:
        po = pd.DataFrame({'NUMBER': np.zeros(0, int), 'n_ref': np.zeros(0, int), 'dxi': np.zeros(0), 'deta': np.zeros(0)})
    po.to_csv(f'{W}/pos_offsets.csv', index=False)
    r = np.hypot(po['dxi'].values, po['deta'].values) / CFG[tel]['scale']
    q = (np.median(r), np.quantile(r, 0.95)) if len(r) else (0.0, 0.0)
    print(f'position offsets: {len(po)} stars refined in >= {OFF_NMIN} of {len(stems)} pass-2 frames; |offset| median {q[0]:.3f} px, '
          f'95% {q[1]:.3f} px, {int((r > 0.5).sum())} > 0.5 px', flush=True)
    return po.set_index('NUMBER')

if __name__ == '__main__':
    stems = sorted(os.path.basename(p)[:-len('_proc_forced_catalog.csv')] for p in glob.glob(f'{FORCED}/*_proc_forced_catalog.csv'))
    if maxf: stems = stems[:maxf]
    p1 = stems[::step1]
    t0 = time.time(); allinfo = []; err2 = []
    ctx = mp.get_context('fork')
    if not os.path.exists(f'{W}/static_extras.csv'):
        todo = [s for s in p1 if not os.path.exists(f'{W}/pass1/{s}.pkl')]
        print(tel, night, 'pass 1:', len(todo), 'of', len(p1), 'frames', flush=True)
        with ctx.Pool(min(nproc, max(len(todo), 1))) as pool:
            for stem, info in pool.imap_unordered(work, [(s, 1) for s in todo]):
                allinfo.append(info)
                if 'error' in info: print('ERROR pass 1', stem, info['error'], flush=True)
                print('P1', stem, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in info.items() if k != 'stem'}, flush=True)
        err1 = sorted(i.get('stem', '?') for i in allinfo if 'error' in i)
        if err1:
            print(f'FRAME_ERRORS pass 1 {len(err1)}: {" ".join(err1)}', flush=True)
            sys.exit(1)
        STATIC = build_static(p1)
    else:
        STATIC = pd.read_csv(f'{W}/static_extras.csv'); print('using existing static_extras.csv', len(STATIC))
    t1 = time.time()
    todo = [s for s in stems if not os.path.exists(f'{W}/raw_ref/{s}.pkl')]
    print(tel, night, 'pass 2:', len(todo), 'frames to do', flush=True)
    with ctx.Pool(nproc) as pool:
        for stem, info in pool.imap_unordered(work, [(s, 2) for s in todo]):
            allinfo.append(info)
            if 'error' in info:
                err2.append(stem); print('ERROR pass 2', stem, info['error'], flush=True)
            print('P2', stem, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in info.items() if k != 'stem'}, flush=True)
    if err2:
        print(f'FRAME_ERRORS pass 2 {len(err2)}: {" ".join(sorted(err2))}', flush=True)
        sys.exit(1)
    if not os.path.exists(f'{W}/pos_offsets.csv'):
        POSOFF = build_offsets(stems)
    else:
        POSOFF = pd.read_csv(f'{W}/pos_offsets.csv').set_index('NUMBER'); print('using existing pos_offsets.csv', len(POSOFF))
    HS_NIGHT = night_hs(stems)
    print('pass 3 fit half-size (night-constant):', HS_NIGHT, flush=True)
    t2 = time.time(); err3 = []
    todo = [s for s in stems if not os.path.exists(f'{W}/raw/{s}.pkl')]
    print(tel, night, 'pass 3:', len(todo), 'frames to do', flush=True)
    with ctx.Pool(nproc) as pool:
        for stem, info in pool.imap_unordered(work, [(s, 3) for s in todo]):
            allinfo.append(info)
            if 'error' in info:
                err3.append(stem); print('ERROR pass 3', stem, info['error'], flush=True)
            print(stem, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in info.items() if k != 'stem'}, flush=True)
    print('total wall', time.time() - t0, 'pass1 wall', t1 - t0, 'pass2 wall', t2 - t1, 'pass3 wall', time.time() - t2, flush=True)
    json.dump(allinfo, open(f'{W}/log/timing_{int(t0)}.json', 'w'), default=str)
    nraw = len(glob.glob(f'{W}/raw/*.pkl'))
    nforced = len(glob.glob(f'{FORCED}/*_proc_forced_catalog.csv')) if not maxf else len(stems)
    bad = False
    if err3:
        print(f'FRAME_ERRORS {len(err3)}: {" ".join(sorted(err3))}', flush=True); bad = True
    if nraw != nforced:
        print(f'FRAME_COUNT_MISMATCH raw={nraw} forced={nforced}', flush=True); bad = True
    if bad:
        sys.exit(1)
    print(f'RUN_NIGHT_OK frames={nraw}', flush=True)
