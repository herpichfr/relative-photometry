#!/bin/bash
# repair_night.sh NIGHT SET [--force] -- ratio re-flat of every T80S <NIGHT>/*_proc.fits with the new twilight master of SET,
# then swap: originals -> /mnt/sto01/scratch/flatfix_old/T80S/reduced/<NIGHT>/orig_proc, old master/coldpix -> calib/superseded/,
# new master/coldpix -> calib/.  Marker REPAIR_DONE <NIGHT> in logs/<NIGHT>.repair.state.  Rerun-safe: refuses if FLATFIX already done.
set -uo pipefail
N=$1; SET=$2; FORCE=${3:-}
F=/ssdsto1/data/mnt/flatfix_all; P=/mnt/sto01/T80S/reduced/$N; O=/mnt/sto01/scratch/flatfix_old/T80S/reduced/$N
REPAIR=/home/herpich/Dropbox/relative-photometry/tests/reports/flatfix_night47/repair_flat.py
ST=$F/logs/$N.repair.state; LOG=$F/logs/$N.repair.log
log() { echo "$(date '+%F %T') $*" >> $LOG; }
fail() { log "REPAIR_FAIL $N: $*"; exit 1; }
grep -qx "REPAIR_DONE" $ST 2>/dev/null && { log "already done"; exit 0; }
OLD=$(ls $P/calib/master_flat_*_dome.fits 2>/dev/null); [ $(echo "$OLD" | wc -w) -eq 1 ] || fail "old master: '$OLD'"
FILT=$(basename $OLD | sed -E 's/master_flat_(.*)_dome.fits/\1/')
NEWSET=$F/set$SET/calib/master_flat_${FILT}_sky.fits; [ -s $NEWSET ] || fail "new master $NEWSET missing"
NEW=$F/masters/$N/master_flat_${FILT}_sky.fits
if [ ! -s $NEW ]; then mkdir -p $F/masters/$N && python $F/sanitize_master.py $NEWSET $OLD $NEW >> $LOG 2>&1 || fail "sanitize master"; fi
NCP=$F/set$SET/calib/coldpix_${FILT}_sky.fits
OCP=$P/calib/coldpix_${FILT}_dome.fits
NF=$(ls $P/*_proc.fits | wc -l); [ $NF -gt 0 ] || fail "no frames"
[ -e $O/orig_proc ] && fail "$O/orig_proc exists"
log "repair $N set$SET filt=$FILT nf=$NF old=$OLD new=$NEW force=$FORCE"
mkdir -p $P/flatfix_new || fail mkdir
python $REPAIR --old-flat $OLD --new-flat $NEW --src-dir $P --out-dir $P/flatfix_new --np ${REPAIR_NP:-3} $FORCE >> $LOG 2>&1 || fail "repair_flat.py rc=$?"
NN=$(ls $P/flatfix_new/*_proc.fits | wc -l); [ $NN -eq $NF ] || fail "repaired $NN != $NF"
# swap (renames on the same NFS export)
mkdir -p $O/orig_proc $P/calib/superseded || fail mkdir2
for f in $P/flatfix_new/*_proc.fits; do b=$(basename $f); mv $P/$b $O/orig_proc/$b && mv $f $P/$b || fail "swap $b"; done
rmdir $P/flatfix_new || fail "flatfix_new not empty"
mv $OLD $P/calib/superseded/$(basename $OLD .fits)_pre_fix.fits || fail "mv old master"
[ -e $OCP ] && { mv $OCP $P/calib/superseded/$(basename $OCP .fits)_pre_fix.fits || fail "mv old coldpix"; }
cp -p $NEW $P/calib/ || fail "cp new master"
[ -e $NCP ] && cp -p $NCP $P/calib/
NX=$(python - $P <<'PY'
import glob, sys
from astropy.io import fits
print(sum(bool(fits.getheader(p, 0).get('FLATFIX')) for p in glob.glob(sys.argv[1] + '/*_proc.fits')))
PY
)
[ "$NX" -eq $NF ] || fail "FLATFIX on $NX of $NF frames"
echo REPAIR_DONE >> $ST; log "REPAIR_DONE $N ($NF frames)"
