#!/bin/bash
# In fizhang-cx: build /cx/cx_gemm2.hip into /cx/k/cx_gemm2 when it changed (one resource line a kernel), then run
# each "T:variant[:pol]" on GPU 0. Before each run wait (up to WAIT s) until the KFD list has stayed empty for 3 s;
# during the run sample it every 0.2 s: a second holder (a neighbor) marks the run CONTAMINATED.
set -uo pipefail
ulimit -c 0
mkdir -p /cx/k && cd /cx/k
WAIT=${WAIT:-900}
cp /cx/cx_gemm2.hip . && sed -i 's/\x0d//' cx_gemm2.hip
md5sum cx_gemm2.hip
if [ ! -x cx_gemm2 ] || ! cmp -s cx_gemm2.hip cx_gemm2.built.hip; then
  hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_gemm2 cx_gemm2.hip > build2.log 2>&1
  rc=$?
  grep -E 'error' build2.log | head -20
  sed 's/.*remark: //' build2.log | awk '
    /^Function Name:/ { if (f != "") print f, v, s, o; f = $3; v = s = o = ""; next }
    /^ *VGPRs:/ { v = "vgpr=" $2 }
    /^ *ScratchSize/ { s = "scratch=" $(NF - 1) }
    /^ *Occupancy/ { o = "occ=" $(NF - 1) }
    END { if (f != "") print f, v, s, o }'
  [ $rc = 0 ] || { echo BUILD_FAILED; exit 1; }
  cp cx_gemm2.hip cx_gemm2.built.hip
else
  echo "binary up to date"
fi
for a in "$@"; do
  IFS=: read -r T V POL <<< "$a"
  POL=${POL:-5}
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
  HIP_VISIBLE_DEVICES=0 timeout -s KILL 300 ./cx_gemm2 $T $V $POL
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
