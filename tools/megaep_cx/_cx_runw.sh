#!/bin/bash
# In fizhang-cx: run the already built /cx/k/cx_gemm1 for each "T:variant[:cap[:pol[:tails]]]" on GPU 0. Before each run wait (up to WAIT s)
# until the KFD list has stayed empty for 3 s; during the run sample it every 0.2 s: a second holder (a neighbor) marks
# the run CONTAMINATED.
set -uo pipefail
cd /cx/k
WAIT=${WAIT:-900}
test -x cx_gemm1 || { echo "ABORT: no binary"; exit 1; }
[ cx_gemm1 -nt cx_gemm1.hip ] || { echo "ABORT: binary older than source"; exit 1; }
md5sum cx_gemm1.hip
for a in "$@"; do
  IFS=: read -r T V CAP POL TS <<< "$a"
  CAP=${CAP:-0}
  POL=${POL:-0}
  TS=${TS:--1}
  t0=$(date +%s); idle=0
  while :; do
    n=$(ls /sys/class/kfd/kfd/proc | wc -l)
    if [ "$n" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -ge 15 ] && break
    if [ $(($(date +%s) - t0)) -ge $WAIT ]; then echo "KFD_BUSY for ${WAIT}s before T=$T V=$V"; exit 2; fi
    sleep 0.2
  done
  echo "idle after $(($(date +%s) - t0))s"
  echo 0 > /tmp/cx_run.max
  touch /tmp/cx_run.flag
  (
    while [ -e /tmp/cx_run.flag ]; do
      n=$(ls /sys/class/kfd/kfd/proc | wc -l)
      m=$(cat /tmp/cx_run.max)
      [ "$n" -gt "$m" ] && echo "$n" > /tmp/cx_run.max
      sleep 0.2
    done
  ) &
  mon=$!
  HIP_VISIBLE_DEVICES=0 timeout -s KILL 300 ./cx_gemm1 $T $V $CAP $POL $TS
  echo "rc=$?"
  rm -f /tmp/cx_run.flag
  wait $mon
  mx=$(cat /tmp/cx_run.max)
  [ "$mx" -gt 1 ] && echo "CONTAMINATED: up to $mx KFD holders during T=$T V=$V"
  for i in $(seq 40); do
    n=$(ls /sys/class/kfd/kfd/proc | wc -l)
    [ "$n" = 0 ] && break
    sleep 0.25
  done
  [ "$n" != 0 ] && echo "CONTAMINATED n=$n after T=$T V=$V"
done
echo ===DONE
