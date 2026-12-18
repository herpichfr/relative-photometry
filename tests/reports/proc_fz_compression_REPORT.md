# T80S proc.fits compression (RICE_1 q=16) — report

Date: 2026-12-17 to 2026-12-18. Tool: `scripts/storage/proc_fz.py` (tests: `tests/test_proc_fz.py`).

## Why

`/mnt/sto01` was at 70 % (6.3 TB used of 9.1 TB). 3,028 T80S `*_proc.fits` frames, about 1.37–1.40 GB each,
accounted for 4.18 TB of it. The user's decision was to compress them first, and to delete processed images
whose catalogues are analysed only if compression did not free enough space. It did.

## Choice of compression (one-frame test, 20260120/TOO-20260121-014712, 1.393 GB)

| Method | Size | Saving | SCI max abs(d) | rms(d)/median(ERR) | DQ |
|---|---|---|---|---|---|
| lossless GZIP_2 (tile) | 0.781 GB | 44.0 % | 0 | 0 | identical |
| **RICE_1 q=16** | **0.259 GB** | **81.4 %** | 0.90 ADU | 0.022 | identical |
| RICE_1 q=4 | 0.196 GB | 85.9 % | 3.61 ADU | 0.088 | identical |
| gzip -6 whole file | 0.882 GB | 36.7 % | 0 | 0 | identical |

The user chose q=16: RICE_1 with SUBTRACTIVE_DITHER_2 for the float planes (SCI, ERR, WEIGHT). Integer DQ and the
binary tables are lossless. Each original is deleted only after its compressed copy passes verification.

## Tool

`proc_fz.py compress|decompress <night dir> [--workers N] [--log TSV]`

- **Verification:** for each tile, abs(d) must be at most 0.5*ZSCALE + 1 ULP.
- **Exact data:** DQ and the tables must be identical.
- **Headers:** they must be identical, except for the CHECKSUM/DATASUM values, which are recomputed in their
  original positions.
- **Deletion:** the original is removed only after verification passes (`proc_fz.py:671`).
- **psf/ symlinks:** the links in `<night>/psf/` to `*_proc.fits` dangle until the night is decompressed.
- **Tests:** `tests/test_proc_fz.py` has 20 tests. All pass, last re-run on 2026-12-18.

Trial on copies of two 20260121 frames (in `/ssdsto1/data/mnt`):

- 2.785 GB became 0.517 GB.
- Running compress a second time found nothing to do.
- Decompress restored the exact file sizes.
- SCI max abs(d) was 0.90–0.91 ADU with rms 0.42, against a plane MAD-sigma of about 44.
- ERR max abs(d) was 0.024; DQ and the CATALOG/CATFLAGS tables were identical.

## Production runs

| Run | Unit / log | Nights | Frames | Before | After | FAIL |
|---|---|---|---|---|---|---|
| batch | `compress_logs/compress_batch_20261217_1157` | 61 | 3,068 | 4,240.4 GB | 752.6 GB | 0 |
| follow-up (0124, 0126) | `compress_logs/compress_late_20261218_1133` | 2 | 81 | 112.9 GB | 20.9 GB | 0 |
| **total** | | **63** | **3,149** | **4,353.4 GB** | **773.6 GB (ratio 0.178)** | **0** |

- **Disk:** `/mnt/sto01` went from 70 % (6.3 TB used) to 35 % (3.2 TB used), freeing 3.58 TB.
  0 uncompressed `*_proc.fits` remain under `/mnt/sto01/T80S/reduced/<night>/`.
- **Residuals:**
  - SCI verification residual, mean rms over all frames: 0.54 ADU.
  - Largest single-frame rms: 1.12 ADU.
  - Largest abs(d): 2.28 ADU (20251104/TOO-20251105-031228). This is a high-sky frame, and the per-tile
    quantisation step scales with the noise; the value is within its per-tile bound.
- **Speed:** about 88 s per frame per worker over NFS, with 4 workers. The batch ran 2026-12-17 15:07 to
  2026-12-18 11:29, paused during two MC0087 ties.
- **Pause during ties:** the night pipelines of 20260124 and 20260126 paused the batch for the duration of the
  tie. They sent SIGSTOP to the bash loop between frames and SIGCONT when the tie ended.
- **Follow-up run:** 20260124 and 20260126 were done separately because the batch's night list was fixed before
  those nights existed.

## Consequences for later work

- **Catalogue work needs no decompression.** This covers relphot search, reload-search, analyze, ties,
  re-matches, the web and the DB.
- **Pixel or header work needs decompression first.** Before psf_redo, row4616 repairs, ingest or a robo43
  re-run on a night, run `python3 scripts/storage/proc_fz.py decompress <night dir>`. That also restores the
  psf/ symlinks.
- **New nights** are written as `*_proc.fits` by the pipeline. Compress them with
  `proc_fz.py compress --workers 4 <night dir>` once the night's pipeline (PSF and tie) is done.
