#!/bin/bash
# run_chain.sh OUT_DIR STEM -- the ROBO43 branch of scripts/psf/psf_night.sh (step_relphot) on a synthetic or validation
# night built by make_synthetic_night.py: relphot reference --aper 0, lightcurves, clip_lc.py 4.0 15, search
# --snr-threshold 5.5 --no-plot. Same arguments as production. Runs in OUT_DIR/relphot (night.npz must exist there),
# logs to OUT_DIR/relphot/relphot.log; prints RELPHOT_DONE or RELPHOT_FAIL and exits 0 / 1.
# Image-pipeline rule: launch under systemd-run --user (run_all.sh does) -- never nohup / & from the Claude shell.
set -uo pipefail
[ $# -eq 2 ] || { echo "usage: $0 OUT_DIR STEM" >&2; exit 2; }
OUT=$(readlink -f "$1"); STEM=$2
case "$OUT" in
  /ssdsto1/data/tmp/test_cadence/*|/ssdsto1/data/mnt/cadence_smoke/*) ;;
  *) echo "refusing: OUT_DIR must be under /ssdsto1/data/tmp/test_cadence or /ssdsto1/data/mnt/cadence_smoke ($OUT)" >&2; exit 2 ;;
esac
REPO=/home/herpich/Dropbox/relative-photometry
export TMPDIR=/ssdsto1/data/mnt OMP_NUM_THREADS=2
cd "$OUT/relphot" 2>/dev/null || { echo "RELPHOT_FAIL no $OUT/relphot"; exit 1; }
[ -s night.npz ] || { echo "RELPHOT_FAIL no night.npz in $OUT/relphot"; exit 1; }
# start fresh (clip_lc.py would reuse an old lc/preclip/); night.npz is kept
rm -rf lc ref.npz ref_frames.csv ref_reference.csv ref_tiles.csv relphot.log
mkdir -p lc
rp() { echo "== $(date +%T) $*"; local t0=$SECONDS; "$@"; local r=$?; echo "   [$((SECONDS - t0)) s] exit $r"; [ $r -eq 0 ] || echo "RELPHOT_FAIL: $1 $2"; return $r; }
{
  rp relphot reference night.npz --out ref.npz --aper 0 &&
  rp relphot lightcurves night.npz ref.npz --out lc/$STEM &&
  rp python "$REPO/scripts/psf/clip_lc.py" "$OUT/relphot" $STEM 4.0 15 &&
  rp relphot search night.npz ref.npz lc/$STEM.npz --transits-dir lc/susp_transits --variables-dir lc/susp_var --no-plot --snr-threshold 5.5 &&
  echo "RELPHOT_DONE $OUT"
} > relphot.log 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "RELPHOT_FAIL $OUT (see $OUT/relphot/relphot.log)"; tail -n 5 relphot.log; exit 1; fi
for f in members.npz starstats.parquet lightcurves.parquet search_metrics.parquet; do
  [ -s "lc/${STEM}_$f" ] || { echo "RELPHOT_FAIL missing lc/${STEM}_$f"; exit 1; }
done
grep -h "flag relaxation" relphot.log | sort -u
echo "RELPHOT_DONE $OUT"
