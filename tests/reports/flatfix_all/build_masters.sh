#!/bin/bash
# build the new twilight masters (robo43 main 1b9d21c) for the four flat input sets
set -u
F=/ssdsto1/data/mnt/flatfix_all
cp /mnt/sto01/T80S/reduced/20251224/t80s_20251224.toml $F/t80s.toml
for s in 13 22 21 G; do
  D=$F/set$s; mkdir -p $D/calib $D/out
  echo "$(date '+%F %T') START set$s"
  robo43 reduce --instrument t80s --config $F/t80s.toml --clobber --calibdir $D/calib --outdir $D/out \
     --logfile $D/build.reduce.log $(cat $F/inputs_set$s.txt) > $D/build.out 2>&1
  rc=$?; echo "$(date '+%F %T') END set$s rc=$rc $(ls $D/calib | tr '\n' ' ')"
  [ $rc -eq 0 ] || { echo BUILD_FAIL; exit 1; }
done
echo BUILD_DONE
