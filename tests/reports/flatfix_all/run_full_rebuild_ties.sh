#!/bin/bash
# Ties after the 2026-10-13 full rebuild (twilight-flat repair of every T80S night, PSF pass 3 + night-constant half-size, DB wiped
# and reloaded): SPLUS-n05n45 tie (0610+0629, both core) and MC0087 loose tie (core 1104-1107, anchor 1105), then ONE analyze --all.
# No drop step: the DB was truncated, there is no previous run.  Log: $M/mn_full_rebuild_ties.log (markers TIE_DONE / TIE_FAIL).
set -uo pipefail
export OMP_NUM_THREADS=2 TMPDIR=/ssdsto1/data/mnt
T=/mnt/sto01/T80S/reduced; M=$T/multinight
LOG=$M/mn_full_rebuild_ties.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
fail() { say "TIE_FAIL $*"; exit 1; }
step() { say "== $*"; local t0=$SECONDS; "$@" >> "$LOG" 2>&1 || fail "$*"; say "   [$((SECONDS - t0)) s]"; }
tie() {   # tie STEM "NIGHTS" LOOSE(or -)
  local S=$1 NIGHTS=$2 LOOSE=$3 N
  [ ! -e "$M/$S.npz" ] || fail "$M/$S.npz exists"
  for N in $NIGHTS; do
    [ -f "$T/$N/psf/PROVENANCE.txt" ] && [ -f "$T/$N/relphot/lc/night_lc.npz" ] || fail "night $N is not PSF-processed"
  done
  if [ "$LOOSE" = - ]; then
    step relphot multinight $(for N in $NIGHTS; do echo -n "$T/$N/relphot "; done) --labels "$(echo $NIGHTS | tr ' ' ',')" --out "$M/$S"
  else
    step relphot multinight $(for N in $NIGHTS; do echo -n "$T/$N/relphot "; done) --labels "$(echo $NIGHTS | tr ' ' ',')" --loose $LOOSE --out "$M/$S"
  fi
  step relphot multisearch "$M/$S.npz" --out-dir "$M/${S}_search"
  step relphot db load-multinight "$M/$S" --search-dir "$M/${S}_search"
}
cd "$M" || fail "cd $M"
step bash /home/herpich/Dropbox/relative-photometry/deploy/backup.sh
tie mn_0610_0629_full_psf "20250610 20250629" -
tie mn_1104_1224_full_psf "20251104 20251105 20251106 20251107 20251112 20251118 20251130 20251201 20251204 20251206 20251207 20251208 20251209 20251210 20251211 20251218 20251219 20251220 20251222 20251224" \
    20251112,20251118,20251130,20251201,20251204,20251206,20251207,20251208,20251209,20251210,20251211,20251218,20251219,20251220,20251222,20251224
for i in 1 2 3 4 5; do
  say "== relphot db analyze --all --keep-vetted (attempt $i)"; t0=$SECONDS
  if relphot db analyze --all --keep-vetted > "$M/mn_full_rebuild_analyze.log" 2>&1; then say "   [$((SECONDS - t0)) s]"; break; fi
  grep -q DeadlockDetected "$M/mn_full_rebuild_analyze.log" || fail "analyze (see mn_full_rebuild_analyze.log)"
  [ $i -eq 5 ] && fail "analyze, 5 deadlocks"
  say "   deadlock, retry in 60 s"; sleep 60
done
step bash /home/herpich/Dropbox/relative-photometry/deploy/backup.sh
say "TIE_DONE"
