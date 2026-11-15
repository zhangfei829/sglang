#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of cx_layer.hip from the /cx sources (arm a) and with the files of NEW
# (default cx_layer.hip cx_gemm1.hip) taken from /cx/next2 (arm b). Every kernel of a compared with b's (kernels only
# in b are not compared); then b's full build, its spills and the resource usage of the kernels matching KPAT.
set -uo pipefail
W=/cx/kp
NEW=${NEW:-cx_layer.hip cx_gemm1.hip}
KPAT=${KPAT:-g1fourp}
rm -rf $W && mkdir -p $W/a $W/b || exit 1
for f in cx_layer.hip cx_gemm1.hip cx_gemm2.hip cx_stage2.hip; do
  cp /cx/$f $W/a/ && cp /cx/$f $W/b/ || exit 1
done
for f in $NEW; do cp /cx/next2/$f $W/b/ || exit 1; done
sed -i 's/\x0d//' $W/a/*.hip $W/b/*.hip
md5sum $W/a/*.hip $W/b/*.hip
for d in a b; do
  (cd $W/$d && hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o cx_layer.s cx_layer.hip > dev.log 2>&1; echo "$d device rc=$?") &
done
(cd $W/b && hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_layer cx_layer.hip > build_l.log 2>&1; echo "b full build rc=$?") &
wait
grep -h -E 'error' $W/a/dev.log $W/b/dev.log $W/b/build_l.log | head -n 20
wc -l $W/a/cx_layer.s $W/b/cx_layer.s
echo "--- every kernel of a in b"
MINL=${MINL:-10} ALL=0 bash /cx/_cx_isacmp.sh $W/a/cx_layer.s $W/b/cx_layer.s
echo "--- kernels of b matching $KPAT"
grep -oE "^_Z[A-Za-z0-9_]*${KPAT}[A-Za-z0-9_]*:" $W/b/cx_layer.s | tr -d ':'
echo "--- b's full build: kernels that spill"
sed 's/.*remark: //' $W/b/build_l.log | grep -cE '^ *ScratchSize' | sed 's/^/resource lines: /'
sed 's/.*remark: //' $W/b/build_l.log | grep -E '^ *ScratchSize' | grep -cvE ': 0 \[' | sed 's/^/spilling: /'
echo "--- resource usage of $KPAT"
sed 's/.*remark: //' $W/b/build_l.log | grep -A 14 -E "Function Name: _Z[A-Za-z0-9_]*${KPAT}" | grep -E 'Function Name|VGPRs|AGPRs|SGPRs|ScratchSize|Occupancy|LDS Size'
ls -la $W/b/cx_layer
echo "===NEWISA_DONE"
