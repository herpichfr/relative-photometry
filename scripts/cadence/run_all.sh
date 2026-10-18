#!/bin/bash
# run_all.sh -- the queued orchestrator of the cadence test (plan: PLAN_CADENCE_TEST.md). Launch, from anywhere:
#
#   systemd-run --user --unit=cadence-test --collect -p MemoryMax=16G -p MemorySwapMax=0 \
#     --setenv=PATH="/home/herpich/py313/bin:$PATH" --setenv=VIRTUAL_ENV=/home/herpich/py313 \
#     --setenv=TMPDIR=/ssdsto1/data/mnt \
#     /bin/bash /home/herpich/Dropbox/relative-photometry/scripts/cadence/run_all.sh
#
# 1. waits (polling every 60 s) while the systemd user units t80s-20251229 or t80s-20251230 are active;
# 2. steps, each with <STEP>.log and <STEP>.DONE in /ssdsto1/data/tmp/test_cadence/logs/ (a step with a DONE marker is
#    skipped, so a rerun resumes):  BUILD (both nights, validation + c90 mode) -> CHAIN (4 relphot chains) -> VALIDATE
#    (both nights must reproduce production, else VALIDATION_FAIL and stop) -> SETUPDB (scratch databases, analyze) ->
#    PLOT -> METRICS -> ALL_DONE;
# 3. any failure writes <STEP>_FAIL (VALIDATION_FAIL for VALIDATE) and exits non-zero; nothing in /mnt/sto01 or the
#    production database is written.
set -uo pipefail
ROOT=/ssdsto1/data/tmp/test_cadence
CAD=/home/herpich/Dropbox/relative-photometry/scripts/cadence
LOGS=$ROOT/logs
mkdir -p "$LOGS" "$ROOT/figures" "$ROOT/metrics" /ssdsto1/data/mnt
exec >> "$LOGS/run_all.log" 2>&1
export TMPDIR=/ssdsto1/data/mnt MPLBACKEND=Agg
NIGHTS="20250909 20250911"
stem_of() { case $1 in 20250909) echo wasp4_psf ;; 20250911) echo wasp145_psf ;; esac; }
say() { echo "$(date '+%F %T') $*"; }

say "##### run_all.sh start (pid $$)"
while systemctl --user is-active --quiet t80s-20251229 || systemctl --user is-active --quiet t80s-20251230; do
  say "waiting: a T80S unit is active"; sleep 60
done
say "no T80S unit active, starting"

# step NAME FAILMARK FUNCTION
step() {
  local name=$1 failmark=$2 fn=$3
  if [ -f "$LOGS/$name.DONE" ]; then say "== skip $name (DONE marker)"; return 0; fi
  rm -f "$LOGS/$failmark"
  say "== $name"; local t0=$SECONDS
  if "$fn" > "$LOGS/$name.log" 2>&1; then
    touch "$LOGS/$name.DONE"; say "   $name ok [$((SECONDS - t0)) s]"
  else
    touch "$LOGS/$failmark"; say "   $name FAILED [$((SECONDS - t0)) s] -> $failmark (see $LOGS/$name.log)"; tail -n 5 "$LOGS/$name.log"; exit 1
  fi
}

do_build() {
  local N
  for N in $NIGHTS; do
    python "$CAD/make_synthetic_night.py" /mnt/sto01/ROBO43/reduced/$N /mnt/sto01/ROBO43/raw/$N $ROOT/$N/ref --block 1 --use 1 || return 1
    python "$CAD/make_synthetic_night.py" /mnt/sto01/ROBO43/reduced/$N /mnt/sto01/ROBO43/raw/$N $ROOT/$N/c90 --block 4 --use 3 --suffix _c90 || return 1
  done
}
do_chain() {
  local N S
  for N in $NIGHTS; do
    S=$(stem_of $N)
    bash "$CAD/run_chain.sh" $ROOT/$N/ref $S || return 1
    bash "$CAD/run_chain.sh" $ROOT/$N/c90 ${S}_c90 || return 1
  done
}
do_validate() {
  local N rc=0
  for N in $NIGHTS; do
    python "$CAD/validate_ref.py" --prod-dir /mnt/sto01/ROBO43/reduced/$N --ref-dir $ROOT/$N/ref/relphot --stem $(stem_of $N) || rc=1
  done
  return $rc
}
do_setupdb() { bash "$CAD/setup_db.sh" $ROOT; }
do_plot()    { python "$CAD/plot_web_lc.py" --root $ROOT; }
do_metrics() { python "$CAD/metrics.py" --root $ROOT; }

step BUILD    BUILD_FAIL       do_build
step CHAIN    CHAIN_FAIL       do_chain
step VALIDATE VALIDATION_FAIL  do_validate
step SETUPDB  SETUPDB_FAIL     do_setupdb
step PLOT     PLOT_FAIL        do_plot
step METRICS  METRICS_FAIL     do_metrics
touch "$LOGS/ALL_DONE"
say "ALL_DONE"
