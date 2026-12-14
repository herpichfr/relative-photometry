"""frames_for_relphot.py PSFDIR FINALIZE_LOG FILES_OUT LEFT_OUT [--counts-json JSON]

The frame list `relphot ingest` gets for a PSF-processed night: every ``<stem>_proc.fits`` of PSFDIR except
the frames finalize.py reported as ``frame_fail: <stem>`` (the PSF fit failed, no PSF model: every star of such a
frame has FLAGS bits 32 and 128, so it can never carry a reference).  FILES_OUT gets the kept paths (PSFDIR/<stem>_proc.fits,
sorted, one per line), LEFT_OUT the stems left out (one per line, empty when none).

Prints ``FRAMES total=N left_out=K used=M`` and exits 0.  Exits 1, writing nothing, when FINALIZE_LOG has no
``FINALIZE_OK`` line, a reported stem has no ``<stem>_proc.fits`` in PSFDIR, or ``--counts-json`` (psf_flag_counts.json)
holds a different ``frame_fail`` count than the log lists.
"""
import json
import re
import sys
from pathlib import Path


def frame_fail_stems(finalize_log_text):
    """The stems of the ``frame_fail: <stem>`` lines of a finalize.py log; None when the log has no FINALIZE_OK line."""
    if not re.search(r'^FINALIZE_OK\b', finalize_log_text, re.M):
        return None
    return sorted(set(re.findall(r'^frame_fail: (\S+)\s*$', finalize_log_text, re.M)))


def select_frames(psf_dir, finalize_log_text, counts_json_text=None):
    """(kept paths, left-out stems) for ``psf_dir``; raises ValueError on an inconsistency (see the module docstring)."""
    fails = frame_fail_stems(finalize_log_text)
    if fails is None:
        raise ValueError('finalize log has no FINALIZE_OK line')
    if counts_json_text is not None:
        n_json = int(json.loads(counts_json_text)['frame_fail'])
        if n_json != len(fails):
            raise ValueError(f'psf_flag_counts.json frame_fail={n_json} but the finalize log lists {len(fails)} frame_fail stems')
    psf_dir = Path(psf_dir)
    all_paths = sorted(psf_dir.glob('*_proc.fits'))
    names = {p.name for p in all_paths}
    for s in fails:
        if f'{s}_proc.fits' not in names:
            raise ValueError(f'frame_fail stem {s} has no {s}_proc.fits in {psf_dir}')
    drop = {f'{s}_proc.fits' for s in fails}
    return [str(p) for p in all_paths if p.name not in drop], fails


def main(argv):
    args = list(argv)
    counts_json = None
    if '--counts-json' in args:
        i = args.index('--counts-json')
        counts_json = args[i + 1]
        del args[i:i + 2]
    if len(args) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    psf_dir, log_path, files_out, left_out = args
    counts_text = Path(counts_json).read_text() if counts_json and Path(counts_json).is_file() else None
    try:
        kept, fails = select_frames(psf_dir, Path(log_path).read_text(), counts_text)
    except (OSError, ValueError, KeyError) as exc:
        print(f'frames_for_relphot: {exc}', file=sys.stderr)
        return 1
    Path(files_out).write_text(''.join(p + '\n' for p in kept))
    Path(left_out).write_text(''.join(s + '\n' for s in fails))
    print(f'FRAMES total={len(kept) + len(fails)} left_out={len(fails)} used={len(kept)}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
