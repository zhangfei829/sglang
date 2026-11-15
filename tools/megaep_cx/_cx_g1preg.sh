#!/bin/bash
# In fizhang-cx, no GPU use: cx_layer.hip with /cx/next2's cx_gemm1.hip and cx_layer.hip, device code compiled once for
# each G1P_PART in PARTS (1: g1fourp's main loop only, 2: its tail loop only, 3: both); g1fourp's resource usage of each
set -uo pipefail
W=/cx/kq
PARTS=${PARTS:-1 2 3}
rm -rf $W && mkdir -p $W || exit 1
md5sum /cx/next2/cx_gemm1.hip /cx/next2/cx_layer.hip
for p in $PARTS; do
  mkdir -p $W/p$p || exit 1
  for f in cx_gemm2.hip cx_stage2.hip; do cp /cx/$f $W/p$p/ || exit 1; done
  for f in cx_layer.hip cx_gemm1.hip; do cp /cx/next2/$f $W/p$p/ || exit 1; done
  sed -i 's/\x0d//' $W/p$p/*.hip
  (cd $W/p$p && hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -DG1P_PART=$p ${XDEF:-} -Rpass-analysis=kernel-resource-usage -c -o x.o cx_layer.hip > build.log 2>&1; echo "part $p rc=$?") &
done
wait
for p in $PARTS; do
  echo "--- part $p"
  grep -h -E 'error' $W/p$p/build.log | head -n 5
  sed 's/.*remark: //' $W/p$p/build.log | grep -A 14 -E 'Function Name: _Z[A-Za-z0-9_]*g1fourp' | grep -E 'VGPRs|SGPRs|ScratchSize'
done
echo "===G1PREG_DONE"
