#!/bin/bash
# C3-1 host: for each job (CHAIN_ENV, then CHAIN_ENV2 .. CHAIN_ENV9 if set) wait until the KFD list has stayed empty for QUIET s
# (default 90; a neighbor looping short runs leaves gaps of 1-2 s, which the 3-s gate of _cx_chain.sh would take), then
# run _cx_run.sh with FILES and that CHAIN_ENV. A try that the chain voided (a neighbor started during it, or the KFD
# stayed busy before a run) waits for quiet again, TRIES tries a job (default 8), all within MAXW s (default 28800);
# any other failure stops. Never touches a process or container other than fizhang-cx.
# Try t of job j goes to /data/fizhang-cx/quietrun_j_t.log; this script prints one line a try and ends with
# ===QUIETRUN_DONE.
set -uo pipefail
cd /data/fizhang-cx || exit 1
QUIET=${QUIET:-90}
MAXW=${MAXW:-28800}
TRIES=${TRIES:-8}
t0=$(date +%s)
el() { echo $(($(date +%s) - t0)); }
finish() { echo "===QUIETRUN_DONE $(date -Is)"; exit "$1"; }
echo "start $(date -Is): QUIET=${QUIET}s MAXW=${MAXW}s TRIES=$TRIES"
echo "FILES=$FILES"
md5sum _cx_quietrun.sh _cx_run.sh _cx_chain.sh
job() {
  local j=$1 env=$2 try q0 now log
  echo "job $j: CHAIN_ENV=$env"
  for try in $(seq "$TRIES"); do
    q0=$(date +%s)
    while :; do
      now=$(date +%s)
      [ "$(ls /sys/class/kfd/kfd/proc | wc -l)" = 0 ] || q0=$now
      [ $((now - q0)) -ge "$QUIET" ] && break
      if [ $((now - t0)) -ge "$MAXW" ]; then
        echo "GIVEUP: no ${QUIET}-s quiet window within ${MAXW}s (job $j, before try $try)"
        finish 2
      fi
      sleep 1
    done
    log=quietrun_${j}_$try.log
    echo "try $j.$try: KFD empty for ${QUIET}s at +$(el)s ($(date -Is))"
    FILES="$FILES" CHAIN_ENV="$env" bash /data/fizhang-cx/_cx_run.sh > "$log" 2>&1
    grep -E 'chain rc=|ABORT' "$log" | tail -n 3
    if grep -qE 'run void|KFD busy for' "$log"; then
      echo "try $j.$try void at +$(el)s, waiting for quiet again"
      continue
    fi
    if ! grep -q '^chain rc=0' "$log"; then
      echo "FAILED: job $j try $try at +$(el)s: $log"
      finish 4
    fi
    echo "try $j.$try finished at +$(el)s: $log"
    return 0
  done
  echo "GIVEUP: job $j, $TRIES tries, all void"
  finish 3
}
job 1 "$CHAIN_ENV"
for j in 2 3 4 5 6 7 8 9; do
  v=CHAIN_ENV$j
  if [ -n "${!v:-}" ]; then job $j "${!v}"; fi
done
finish 0
