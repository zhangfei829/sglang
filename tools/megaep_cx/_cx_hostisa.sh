#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of /cx/cx_layer.hip (arm a) against /cx/next2/cx_layer.hip (arm b), every
# kernel of a compared with b's (for host-only changes: expect every kernel identical), then b's full build.
set -uo pipefail
W=/cx/kh
rm -rf $W && mkdir -p $W/a $W/b || exit 1
for f in cx_layer.hip cx_gemm1.hip cx_gemm2.hip cx_stage2.hip; do
  cp /cx/$f $W/a/ && cp /cx/$f $W/b/ || exit 1
done
cp /cx/next2/cx_layer.hip $W/b/ || exit 1
sed -i 's/\x0d//' $W/a/*.hip $W/b/*.hip
md5sum $W/a/cx_layer.hip $W/b/cx_layer.hip
for d in a b; do
  (cd $W/$d && hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o cx_layer.s cx_layer.hip > dev.log 2>&1; echo "$d device rc=$?") &
done
(cd $W/b && hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_layer cx_layer.hip > build_l.log 2>&1; echo "b full build rc=$?") &
wait
grep -h -E 'error' $W/a/dev.log $W/b/dev.log $W/b/build_l.log | head -n 20
for d in a b; do
  n=$(wc -l < $W/$d/cx_layer.s)
  echo "$d: $n lines"
  [ "$n" -gt 10000 ] || { echo "ABORT: $d assembly too short"; exit 1; }
done
echo "--- layer: every kernel of a in b"
# the layer's one-thread kernels (sigk, waitk, lstamp) are a few instructions long
MINL=5 ALL=0 bash /cx/_cx_isacmp.sh $W/a/cx_layer.s $W/b/cx_layer.s
ls -la $W/b/cx_layer
echo "===HOSTISA_DONE"
