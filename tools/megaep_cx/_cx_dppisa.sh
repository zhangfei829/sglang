#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of cx_layer.hip as q79 runs it (/cx: arm a) and with
# /cx/next2/cx_layer.hip (arm b: CX_DPPROBE, qdispg's LOC parameter). Every kernel of a compared with b's, then a's
# qdispg<true> against b's qdispg<true, false> (the same code under a new name); then b's full build and its spills.
set -uo pipefail
W=/cx/kp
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
(cd $W/b && hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_layer cx_layer.hip > build_l.log 2>&1; echo "b full build rc=$?") &
wait
grep -h -E 'error' $W/a/dev.log $W/b/dev.log $W/b/build_l.log | head -n 20
wc -l $W/a/cx_layer.s $W/b/cx_layer.s
echo "--- layer: every kernel of a in b"
ALL=0 bash /cx/_cx_isacmp.sh $W/a/cx_layer.s $W/b/cx_layer.s
echo "--- qdispg"
grep -oE '^_Z6qdispg[A-Za-z0-9_]*:' $W/a/cx_layer.s | tr -d ':' | sed 's/^/a: /'
grep -oE '^_Z6qdispg[A-Za-z0-9_]*:' $W/b/cx_layer.s | tr -d ':' | sed 's/^/b: /'
ka=$(grep -oE '^_Z6qdispgILb1EEv[A-Za-z0-9_]*:' $W/a/cx_layer.s | tr -d ':' | head -n 1)
kb=$(grep -oE '^_Z6qdispgILb1ELb0EEv[A-Za-z0-9_]*:' $W/b/cx_layer.s | tr -d ':' | head -n 1)
bash /cx/_cx_isapair.sh $W/a/cx_layer.s "$ka" $W/b/cx_layer.s "$kb"
echo "--- b's full build: kernels that spill"
sed 's/.*remark: //' $W/b/build_l.log | grep -cE '^ *ScratchSize' | sed 's/^/resource lines: /'
sed 's/.*remark: //' $W/b/build_l.log | grep -E '^ *ScratchSize' | grep -cvE ': 0 \[' | sed 's/^/spilling: /'
ls -la $W/b/cx_layer
echo "===DPPISA_DONE"
