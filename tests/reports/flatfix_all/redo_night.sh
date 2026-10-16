#!/bin/bash
# redo_night.sh TEL NIGHT -- full PSF redo of a loaded night from its forced catalogues (pass 3 + night-constant half-size):
# old PERM/psf and PERM/relphot -> /mnt/sto01/scratch/psf_prev_20261013/<TEL>/<NIGHT>/, aperture forced/ + *_proc_catalog.csv back
# from scratch/aperture to PERM, old step markers archived, then scripts/psf/psf_night.sh (which moves them back and DB-loads).
set -uo pipefail
TEL=$1; N=$2
P=/mnt/sto01/$TEL/reduced/$N; SCR=/mnt/sto01/scratch/aperture/$TEL/reduced/$N; PREV=/mnt/sto01/scratch/psf_prev_20261013/$TEL/$N
LOGD=/ssdsto1/data/${TEL}_reduced/psf_rerun_logs; ARCH=$LOGD/prev_20261013
LOG=/ssdsto1/data/mnt/flatfix_all/logs/$N.redo.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
fail() { log "REDO_FAIL $TEL $N: $*"; exit 1; }
MOVE_ITEMS="forced relphot relphot_standard_20261002 superseded photometry.log photometry.stdout photometry_status.csv forced.log load_night.log relphot_time.txt relphot_peak_rss_kb run_forced_reanalysis.sh run_forced_reanalysis.log"
STG=/ssdsto1/data/${TEL}_reduced/$N
if ! grep -qx PREP_DONE $LOG.state 2>/dev/null; then
  if true; then
    [ -e $STG ] && fail "staging $STG exists (stale pickles would be reused)"
    log "prep $TEL $N"
    [ -d $SCR/forced ] || fail "$SCR/forced missing"
    [ -e $P/forced ] && fail "$P/forced exists"
    [ -e $PREV ] && fail "$PREV exists"
    mkdir -p $PREV $ARCH || fail mkdir
    for d in psf relphot; do [ -e $P/$d ] && { mv $P/$d $PREV/$d || fail "mv $d"; }; done
    mv $SCR/forced $P/forced || fail "mv forced back"
    nc=$(find $SCR -maxdepth 1 -name '*_proc_catalog.csv' | wc -l)
    find $SCR -maxdepth 1 -name '*_proc_catalog.csv' -exec mv -n -t $P/ {} + || fail "mv catalogues back"
    [ $(find $P -maxdepth 1 -name '*_proc_catalog.csv' | wc -l) -eq $nc ] || fail "catalogue count"
    for it in $MOVE_ITEMS; do [ "$it" = forced ] && continue
      { [ -e $P/$it ] || [ -L $P/$it ]; } && { [ -e $SCR/$it ] || [ -L $SCR/$it ]; } && fail "$it in both PERM and SCR"; done
    for m in state nf log mem.log; do [ -e $LOGD/$N.$m ] && { mv $LOGD/$N.$m $ARCH/$N.$m || fail "archive $m"; }; done
    log "prep ok: $nc catalogues, $(ls $P/forced/*_proc_forced_catalog.csv | wc -l) forced, old psf/relphot in $PREV"
    echo PREP_DONE >> $LOG.state
  fi
fi
log "psf_night.sh $TEL $N (PSF_NP=${PSF_NP:-default} PSF_STEM=${PSF_STEM:-default})"
bash /home/herpich/Dropbox/relative-photometry/scripts/psf/psf_night.sh $TEL $N; rc=$?
log "psf_night.sh rc=$rc: $(tail -n 1 $LOGD/$N.log)"
[ $rc -eq 0 ] || fail "psf_night.sh rc=$rc"
echo REDO_DONE >> $LOG.state; log "REDO_DONE $TEL $N"
