#!/usr/bin/env python
"""repair_flat.py -- re-flat-field robo43 *_proc.fits products by the pixel ratio old_flat/new_flat.

Per frame (SCI is flat-divided: SCI = X / old_flat):
    SCI_new  = SCI_old * (old_flat / new_flat)                      (NaN kept)
    ERR_new  = sqrt(RN_map**2 + max(SCI_new, 0))   [electron]       (robo43 rule, below)
    WEIGHT   = robo43.products.weight.build_weight(ERR_new, DQ)     (zero where DQ & 191 or ERR not finite/<=0)
    DQ, CATALOG, CATFLAGS, WCS: unchanged.   CATALOG/CATFLAGS are NOT re-measured (stale by design, Tier A).
Header (primary): FLATFIX=T, FLATOLDS, FLATNEWS (sha256), one HISTORY line; WEIGHT header cards WHTZEROF/WHTMED refreshed.

ERR rule = robo43 reduce Step 8, /home/herpich/Dropbox/robo43-reduction-pipeline/src/robo43/reduce/frame.py
    lines 596-618: variance = RN_map**2 (electron) + np.maximum(data, 0.0), err = sqrt(max(variance, 0)) -> float32, non-finite -> 0.
    RN_map: frame.py lines 369-378: per amplifier tile read_noise_e (here the header cards RDNS00..15 over the regions TILE00..15,
    IRAF '[x1:x2,y1:y2]', 1-based, trimmed frame).  RN is NOT flat-divided, so var*ratio**2 would be wrong.
Every frame first reproduces its OLD ERR from its OLD SCI with this rule; if the max relative difference exceeds --err-tol (1e-5)
the frame is refused.  Refuses a frame that already has FLATFIX, or whose HISTORY FLATFIL sha256 differs from --old-flat.
Read-only on --src-dir; writes only --out-dir.  Run image jobs under systemd-run with a MemoryMax (about 4-5 GB per worker).
"""
import argparse, datetime, glob, hashlib, json, multiprocessing as mp, os, re, resource, sys, time, warnings
import numpy as np
from astropy.io import fits
from robo43.io.fits_io import write_fits
from robo43.products.weight import build_weight, weight_header_cards

TILE_RE = re.compile(r'\[(\d+):(\d+),(\d+):(\d+)\]')
G = {}   # worker globals (set before fork)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def tiles(header):
    """[(row_slice, col_slice, read_noise_e)] from TILEnn / RDNSnn cards"""
    out = []; i = 0
    while f'TILE{i:02d}' in header:
        m = TILE_RE.fullmatch(str(header[f'TILE{i:02d}']).strip())
        if not m:
            raise ValueError(f'cannot parse TILE{i:02d}={header[f"TILE{i:02d}"]!r}')
        x1, x2, y1, y2 = (int(v) for v in m.groups())
        out.append((slice(y1 - 1, y2), slice(x1 - 1, x2), float(header[f'RDNS{i:02d}'])))
        i += 1
    if not out:
        raise ValueError('no TILEnn cards in header')
    return out


def err_model(sci, tl):
    """frame.py:596-618 (electron branch). sci: float32 SCI. Returns float32 ERR."""
    variance = np.zeros(sci.shape, dtype=np.float64)
    cover = np.zeros(sci.shape, dtype=bool)
    for rs, cs, rn in tl:
        variance[rs, cs] = rn ** 2          # == (read_noise_map ** 2) of frame.py:599
        cover[rs, cs] = True
    if not cover.all():
        raise ValueError('TILEnn regions do not cover the frame')
    del cover
    with np.errstate(invalid='ignore'):
        photon = np.maximum(sci, 0.0)       # frame.py:611
    variance += photon
    del photon
    err = np.sqrt(np.maximum(variance, 0.0)).astype(np.float32)   # frame.py:615
    del variance
    err[~np.isfinite(err)] = 0.0            # frame.py:618
    return err


def err_compare(model, old):
    ok = np.isfinite(old) & (old > 0) & np.isfinite(model) & (model > 0)
    rel = np.abs(model[ok].astype(np.float64) - old[ok]) / old[ok]
    return dict(max_rel=float(rel.max()) if rel.size else 0.0, n_cmp=int(ok.sum()),
                n_bitdiff=int((model != old).sum()),
                n_zero_mismatch=int(((model > 0) != (old > 0)).sum()))


def hist_flat_sha(header):
    joined = ''.join(str(x) for x in header.get('HISTORY', []))
    m = re.search(r'FLATFIL sha256=([0-9a-f]{64})', joined)
    return m.group(1) if m else None


def process(job):
    stem, dry = job
    t0 = time.time()
    src = os.path.join(G['src'], f'{stem}_proc.fits'); dst = None if dry else os.path.join(G['out'], f'{stem}_proc.fits')
    res = dict(stem=stem)
    try:
        if dst and os.path.exists(dst) and not G['overwrite']:
            res['skipped'] = 'exists'; return res
        with fits.open(src, memmap=True) as hdul:
            h0 = hdul[0].header
            if 'FLATFIX' in h0 and not G['force']:
                raise RuntimeError('already has FLATFIX (use --force)')
            hs = hist_flat_sha(h0)
            if hs != G['old_sha'] and not G['force']:
                raise RuntimeError(f'header FLATFIL sha256 {hs} != --old-flat sha256 {G["old_sha"]}')
            if hdul['SCI'].data.dtype.kind != 'f' or hdul['SCI'].data.itemsize != 4 or hdul['SCI'].data.shape != G['shape']:
                raise RuntimeError(f'SCI {hdul["SCI"].data.dtype} {hdul["SCI"].data.shape} unexpected')
            sci_old = np.asarray(hdul['SCI'].data, dtype=np.float32)    # FITS is big-endian: native float32 copy
            err_old = np.asarray(hdul['ERR'].data, dtype=np.float32)
            tl = tiles(h0)
            m_old = err_model(sci_old, tl)
            cmp_ = err_compare(m_old, err_old); del m_old
            res['err_repro'] = cmp_
            if cmp_['max_rel'] > G['err_tol'] or cmp_['n_zero_mismatch'] or cmp_['n_cmp'] == 0:
                raise RuntimeError(f'ERR model does not reproduce the old ERR: {cmp_}')
            if dry:
                res['sec'] = round(time.time() - t0, 1); res['maxrss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
                return res
            sci_new = sci_old * G['ratio']                     # float32 * float32, NaN kept
            err_new = err_model(sci_new, tl)
            dq = np.asarray(hdul['DQ'].data)
            w_old = np.asarray(hdul['WEIGHT'].data)
            w_new = build_weight(err_new, dq)
            res['ratio_stats'] = dict(
                min=float(np.nanmin(G['ratio'])), max=float(np.nanmax(G['ratio'])),
                sci_median_after_over_before=float(np.nanmedian(sci_new[::16, ::16]) / np.nanmedian(sci_old[::16, ::16])),
                nan_pattern_equal=bool((np.isnan(sci_new) == np.isnan(sci_old)).all()),
                wzero_before=float((w_old == 0).mean()), wzero_after=float((w_new == 0).mean()))
            hdul['SCI'].data = sci_new
            hdul['ERR'].data = err_new
            hdul['WEIGHT'].data = w_new
            wh = hdul['WEIGHT'].header
            for key, val, com in weight_header_cards(w_new, bunit=str(hdul['SCI'].header.get('BUNIT', 'electron')).strip()):
                wh[key] = (val, com)
            h0['FLATFIX'] = (True, 'flat re-fielded by ratio old/new')
            h0['FLATOLDS'] = (G['old_sha'],)
            h0['FLATNEWS'] = (G['new_sha'],)
            h0.add_history('FLATFIX %s ratio old/new; ERR+WEIGHT recomputed'
                           % datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
            write_fits(dst, hdul, overwrite=True, checksum=True)
        if G['verify']:
            with fits.open(dst, memmap=True) as o:
                bad = []
                for i, hd in enumerate(o):
                    if hd.verify_checksum() != 1 or hd.verify_datasum() != 1:
                        bad.append(i)
                if bad:
                    raise RuntimeError(f'checksum/datasum invalid in HDU(s) {bad}')
                res['checksum_ok'] = True
        res['sec'] = round(time.time() - t0, 1); res['maxrss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except Exception as e:
        res['error'] = f'{type(e).__name__}: {e}'
        res['sec'] = round(time.time() - t0, 1)
        if dst:
            for p in (dst + '.tmp', dst):    # never leave a partial/unverified output that a rerun would skip
                if os.path.exists(p):
                    os.remove(p)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--old-flat', required=True); ap.add_argument('--new-flat')
    ap.add_argument('--src-dir', required=True); ap.add_argument('--out-dir')
    ap.add_argument('--np', type=int, default=2)
    ap.add_argument('--stems', nargs='+', help='frame stems (with or without _proc.fits); default every *_proc.fits of --src-dir')
    ap.add_argument('--dry-err-check', action='store_true', help='only reproduce the old ERR from the old SCI of the first selected frame; writes nothing')
    ap.add_argument('--err-tol', type=float, default=1e-5)
    ap.add_argument('--overwrite', action='store_true'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-verify', action='store_true')
    a = ap.parse_args()
    if not a.dry_err_check and not (a.new_flat and a.out_dir):
        ap.error('--new-flat and --out-dir are required unless --dry-err-check')
    src = os.path.realpath(a.src_dir)
    if a.stems:
        stems = [s[:-len('_proc.fits')] if s.endswith('_proc.fits') else s for s in a.stems]
    else:
        stems = sorted(os.path.basename(p)[:-len('_proc.fits')] for p in glob.glob(f'{src}/*_proc.fits'))
    if not stems:
        sys.exit('no frames')
    if a.dry_err_check:
        stems = stems[:1]
    old = np.asarray(fits.getdata(a.old_flat, 0), dtype=np.float32)
    G.update(src=src, out=a.out_dir, shape=old.shape, old_sha=sha256_file(a.old_flat), err_tol=a.err_tol,
             overwrite=a.overwrite, force=a.force, verify=not a.no_verify)
    if not a.dry_err_check:
        new = np.asarray(fits.getdata(a.new_flat, 0), dtype=np.float32)
        if new.shape != old.shape:
            sys.exit(f'flat shapes differ {old.shape} {new.shape}')
        for nm, f in (('old', old), ('new', new)):
            if not (np.isfinite(f).all() and (f > 0).all()):
                sys.exit(f'{nm} flat has non-finite or <=0 pixels (DQ NO_FLAT would change): refusing')
        G['ratio'] = (old.astype(np.float64) / new).astype(np.float32)
        G['new_sha'] = sha256_file(a.new_flat)
        del new
        os.makedirs(a.out_dir, exist_ok=True)
    del old
    print(json.dumps(dict(n_frames=len(stems), np=a.np, old_sha=G['old_sha'], new_sha=G.get('new_sha'), dry=a.dry_err_check)), flush=True)
    t0 = time.time(); nerr = 0
    jobs = [(s, a.dry_err_check) for s in stems]
    with mp.get_context('fork').Pool(max(1, min(a.np, len(jobs)))) as pool:
        for r in pool.imap_unordered(process, jobs):
            print(json.dumps(r), flush=True)
            nerr += 'error' in r
    print(json.dumps(dict(done=len(stems) - nerr, errors=nerr, wall_s=round(time.time() - t0, 1),
                          parent_maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
                          children_maxrss_mb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)), flush=True)
    sys.exit(1 if nerr else 0)


if __name__ == '__main__':
    main()
