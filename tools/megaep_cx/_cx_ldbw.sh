#!/bin/bash
# In fizhang-cx: build /cx/kl/cx_ldbw from /cx/cx_ldbw.hip and run it on GPU 0 once the KFD list has stayed empty for
# 3 s (sampled every 0.2 s during the run: a second holder marks it CONTAMINATED). Env LDBW_MODE: one mode only.
set -uo pipefail
ulimit -c 0
mkdir -p /cx/kl
cd /cx/kl
cp /cx/cx_ldbw.hip .
md5sum cx_ldbw.hip
t0=$(date +%s)
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_ldbw cx_ldbw.hip 2>&1 | grep -v warning | head -n 20
test -x cx_ldbw || { echo "ABORT: build failed"; exit 1; }
[ cx_ldbw -nt cx_ldbw.hip ] || { echo "ABORT: binary older than source"; exit 1; }
echo "build $(($(date +%s) - t0)) s"
t0=$(date +%s); idle=0
while :; do
  n=$(ls /sys/class/kfd/kfd/proc | wc -l)
  if [ "$n" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 15 ] && break
  if [ $(($(date +%s) - t0)) -ge 600 ]; then echo "ABORT: KFD busy for 600 s"; exit 2; fi
  sleep 0.2
done
echo "GATE-OPEN after $(($(date +%s) - t0)) s"
echo 0 > /tmp/cx_ldbw.max
touch /tmp/cx_ldbw.flag
(
  while [ -e /tmp/cx_ldbw.flag ]; do
    n=$(ls /sys/class/kfd/kfd/proc | wc -l)
    m=$(cat /tmp/cx_ldbw.max)
    [ "$n" -gt "$m" ] && echo "$n" > /tmp/cx_ldbw.max
    sleep 0.2
  done
) &
mon=$!
HIP_VISIBLE_DEVICES=0 timeout -s KILL 120 ./cx_ldbw
echo "rc=$?"
rm -f /tmp/cx_ldbw.flag
wait $mon
mx=$(cat /tmp/cx_ldbw.max)
[ "$mx" -gt 1 ] && echo "CONTAMINATED: up to $mx KFD holders"
echo "===DONE"
