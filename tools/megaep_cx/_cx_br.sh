#!/bin/bash
# In fizhang-cx: build cx_gemm1 (one resource line a kernel), then run each "T:variant" argument on GPU 0. Every run is
# gated on an idle GPU set (no KFD process) and re-checked afterwards.
set -uo pipefail
mkdir -p /cx/k && cd /cx/k
cp /cx/cx_gemm1.hip . && sed -i 's/\x0d//' cx_gemm1.hip
md5sum cx_gemm1.hip
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_gemm1 cx_gemm1.hip > build.log 2>&1
rc=$?
grep -E 'error' build.log | head -20
sed 's/.*remark: //' build.log | awk '
  /^Function Name:/ { if (f != "") print f, v, s, o; f = $3; v = s = o = ""; next }
  /^ *VGPRs:/ { v = "vgpr=" $2 }
  /^ *ScratchSize/ { s = "scratch=" $(NF - 1) }
  /^ *Occupancy/ { o = "occ=" $(NF - 1) }
  END { if (f != "") print f, v, s, o }'
[ $rc = 0 ] || { echo BUILD_FAILED; exit 1; }
for a in "$@"; do
  T=${a%%:*}; V=${a##*:}
  n=$(ls /sys/class/kfd/kfd/proc | wc -l)
  if [ "$n" != 0 ]; then echo "KFD_BUSY n=$n before T=$T V=$V"; exit 2; fi
  HIP_VISIBLE_DEVICES=0 timeout -s KILL 300 ./cx_gemm1 $T $V; echo "rc=$?"
  for i in $(seq 40); do n=$(ls /sys/class/kfd/kfd/proc | wc -l); [ "$n" = 0 ] && break; sleep 0.25; done
  [ "$n" != 0 ] && echo "CONTAMINATED n=$n after T=$T V=$V: $(ls /sys/class/kfd/kfd/proc | tr '\n' ' ')"
done
echo ===DONE
