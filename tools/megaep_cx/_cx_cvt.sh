#!/bin/bash
# In fizhang-cx: build and run the fp4 conversion probe cx_cvt.hip on GPU 0, gated on an idle KFD list (3 s empty).
set -uo pipefail
mkdir -p /cx/k && cd /cx/k
cp /cx/cx_cvt.hip . && sed -i 's/\x0d//' cx_cvt.hip
md5sum cx_cvt.hip
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_cvt cx_cvt.hip > cvt_build.log 2>&1
rc=$?
grep -E 'error|warning: .*builtin' cvt_build.log | head -20
[ $rc = 0 ] || { echo BUILD_FAILED; exit 1; }
WAIT=${WAIT:-900}
t0=$(date +%s); idle=0
while :; do
  n=$(ls /sys/class/kfd/kfd/proc | wc -l)
  if [ "$n" = 0 ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 15 ] && break
  if [ $(($(date +%s) - t0)) -ge $WAIT ]; then echo "KFD_BUSY for ${WAIT}s"; exit 2; fi
  sleep 0.2
done
echo "idle after $(($(date +%s) - t0))s"
HIP_VISIBLE_DEVICES=0 timeout -s KILL 60 ./cx_cvt
echo "rc=$?"
echo ===DONE
