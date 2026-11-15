#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of cx_layer.hip and cx_stage2.hip with the delivered sources (/cx: arm a)
# and with /cx/next/cx_gemm2.hip + /cx/next/cx_stage2.hip (arm b), every kernel of a compared with b's
set -uo pipefail
W=/cx/kts
rm -rf $W && mkdir -p $W/a $W/b || exit 1
for f in cx_layer.hip cx_gemm1.hip cx_gemm2.hip cx_stage2.hip; do
  cp /cx/$f $W/a/ && cp /cx/$f $W/b/ || exit 1
done
cp /cx/next/cx_gemm2.hip /cx/next/cx_stage2.hip $W/b/ || exit 1
sed -i 's/\x0d//' $W/a/*.hip $W/b/*.hip
md5sum $W/a/*.hip $W/b/*.hip
for d in a b; do
  for s in cx_layer cx_stage2; do
    (cd $W/$d && hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o $s.s $s.hip > $s.log 2>&1; echo "$d/$s rc=$?") &
  done
done
wait
grep -h -E 'error' $W/a/*.log $W/b/*.log | head -n 20
wc -l $W/a/*.s $W/b/*.s
echo "--- layer: every kernel of a in b"
bash /cx/_cx_isacmp.sh $W/a/cx_layer.s $W/b/cx_layer.s
echo "--- stage-2 bench: every kernel of a in b"
bash /cx/_cx_isacmp.sh $W/a/cx_stage2.s $W/b/cx_stage2.s
echo "--- kernels only in b's stage-2 bench"
grep -oE '^_Z[A-Za-z0-9_]*:' $W/b/cx_stage2.s | sort -u > $W/nb.txt
grep -oE '^_Z[A-Za-z0-9_]*:' $W/a/cx_stage2.s | sort -u > $W/na.txt
comm -13 $W/na.txt $W/nb.txt
echo "===G2TSISA_DONE"
