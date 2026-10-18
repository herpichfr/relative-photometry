#!/bin/bash
# setup_db.sh [ROOT] -- the two scratch databases of the cadence test. ROOT defaults to /ssdsto1/data/tmp/test_cadence.
#   relphot_cadence_ref <- the validation (block 1) runs  ROOT/<N>/ref/relphot
#   relphot_cadence_c90 <- the synthetic 90 s runs         ROOT/<N>/c90/relphot
# For each: create the database if absent (as postgres, OWNER relphot_owner, + q3c), `relphot db init`, `relphot db
# load-night` for both nights, `relphot db analyze --all`. EVERY relphot db command passes --dsn of one of the two scratch
# databases (asserted below); the production DSN is only used to find host/port/owner, never connected for writing.
# The /mnt/sto01 production night dirs are never an input here and nothing is written to the input dirs
# (load-night only writes to the database). Rerunnable: finished load-night steps leave a marker in ROOT/logs.
# Prints SETUPDB_DONE on success; any failure prints SETUPDB_FAIL <what> and exits 1.
set -uo pipefail
ROOT=${1:-/ssdsto1/data/tmp/test_cadence}
case "$ROOT" in /ssdsto1/data/tmp/test_cadence|/ssdsto1/data/tmp/test_cadence/*|/ssdsto1/data/mnt/cadence_smoke|/ssdsto1/data/mnt/cadence_smoke/*) ;;
  *) echo "SETUPDB_FAIL refusing ROOT $ROOT" >&2; exit 2 ;; esac
LOGS=$ROOT/logs; mkdir -p "$LOGS"
ENVF=$HOME/.config/relphot/relphotdb.env
export TMPDIR=/ssdsto1/data/mnt
NIGHTS="20250909 20250911"
stem_of() { case $1 in 20250909) echo wasp4_psf ;; 20250911) echo wasp145_psf ;; esac; }
envval() { grep -m1 "^$1=" "$ENVF" | cut -d= -f2-; }
fail() { echo "SETUPDB_FAIL $*"; exit 1; }

OWNER_DSN=$(envval RELPHOT_DB_DSN); PGPW=$(envval POSTGRES_PASSWORD)
[ -n "$OWNER_DSN" ] && [ -n "$PGPW" ] || fail "no RELPHOT_DB_DSN / POSTGRES_PASSWORD in $ENVF"
# host, port from the owner DSN (postgresql://user:pw@host:port/db)
HP=${OWNER_DSN#*@}; HP=${HP%%/*}; PGHOST=${HP%%:*}; PGPORT=${HP##*:}
BASE=${OWNER_DSN%/*}                                  # postgresql://relphot_owner:pw@host:port
dsn_of() { echo "$BASE/$1"; }
admin() { PGPASSWORD="$PGPW" psql -v ON_ERROR_STOP=1 -h "$PGHOST" -p "$PGPORT" -U postgres "$@"; }
guard() { case "${1##*/}" in relphot_cadence_ref|relphot_cadence_c90) ;; *) fail "refusing DSN of database ${1##*/}" ;; esac; }

for mode in ref c90; do
  DB=relphot_cadence_$mode; DSN=$(dsn_of $DB); guard "$DSN"
  exists=$(admin -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$DB'") || fail "psql (admin) on $DB"
  if [ "$exists" != "1" ]; then
    admin -d postgres -c "CREATE DATABASE $DB OWNER relphot_owner;" || fail "create $DB"
    echo "created $DB"
  fi
  admin -d "$DB" -c "CREATE EXTENSION IF NOT EXISTS q3c;" || fail "q3c in $DB"
  relphot db init --dsn "$DSN" || fail "db init $DB"
  for N in $NIGHTS; do
    S=$(stem_of $N); [ $mode = c90 ] && S=${S}_c90
    D=$ROOT/$N/$mode/relphot
    [ -s "$D/night.npz" ] && [ -s "$D/ref.npz" ] || fail "no night.npz/ref.npz in $D"
    case "$(readlink -f "$D")" in /mnt/sto01/*) fail "input dir under /mnt/sto01: $D" ;; esac
    M=$LOGS/setupdb.$DB.$N.loaded
    if [ -f "$M" ]; then echo "skip load-night $DB $N (marker)"; continue; fi
    relphot db load-night "$D" --telescope ROBO43 --label "$N" --lc-stem "$S" --dsn "$DSN" > "$LOGS/load_night.$DB.$N.log" 2>&1 \
      || { tail -n 5 "$LOGS/load_night.$DB.$N.log"; fail "load-night $DB $N"; }
    tail -n 2 "$LOGS/load_night.$DB.$N.log"
    touch "$M"
  done
  relphot db analyze --all --workers ${CADENCE_WORKERS:-6} --dsn "$DSN" > "$LOGS/analyze.$DB.log" 2>&1 \
    || { tail -n 5 "$LOGS/analyze.$DB.log"; fail "analyze $DB"; }
  tail -n 3 "$LOGS/analyze.$DB.log"
done
echo "SETUPDB_DONE"
