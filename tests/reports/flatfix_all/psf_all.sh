#!/bin/bash
# sequential PSF redo + DB load of every night in date order (list: TEL night needs_repair stem); waits for each night's repair
set -uo pipefail
F=/ssdsto1/data/mnt/flatfix_all
while read -r TEL N REP STEM; do
  [ -z "$TEL" ] && continue
  if [ "$REP" = 1 ]; then
    until grep -qx REPAIR_DONE $F/logs/$N.repair.state 2>/dev/null; do
      grep -q REPAIR_FAIL $F/logs/$N.repair.log 2>/dev/null && { echo "$(date '+%F %T') PSF_ALL_STOPPED: repair of $N failed"; exit 1; }
      grep -q REPAIRS_STOPPED $F/logs/repairs_all.log 2>/dev/null && { echo "$(date '+%F %T') PSF_ALL_STOPPED: repairs stopped"; exit 1; }
      sleep 60
    done
  fi
  echo "$(date '+%F %T') redo $TEL $N"
  if [ "$STEM" != - ]; then export PSF_STEM=$STEM; else unset PSF_STEM; fi
  bash $F/redo_night.sh $TEL $N || { echo "$(date '+%F %T') PSF_ALL_STOPPED at $TEL $N"; exit 1; }
  echo "$(date '+%F %T') done $TEL $N"
done < $F/psf_list.txt
echo "$(date '+%F %T') PSF_ALL_DONE"
