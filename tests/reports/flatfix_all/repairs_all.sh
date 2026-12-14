#!/bin/bash
# sequential flat repairs of every contaminated T80S night (list: night set force)
set -uo pipefail
F=/ssdsto1/data/mnt/flatfix_all
while read -r N SET FORCE; do
  [ -z "$N" ] && continue
  echo "$(date '+%F %T') repair $N set$SET $FORCE"
  bash $F/repair_night.sh $N $SET $FORCE || { echo "$(date '+%F %T') REPAIRS_STOPPED at $N"; exit 1; }
done < $F/repair_list.txt
echo "$(date '+%F %T') REPAIRS_ALL_DONE"
