#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of cx_layer.hip and cx_stage2.hip with the sources q74 ran (/cx: arm a,
# the destinations ahead only as P & 8589934592) and with /cx/next2/cx_gemm2.hip, cx_stage2.hip, cx_layer.hip (arm b,
# the destinations ahead by default, P & 8589934592 the old way). Every kernel of a compared with b's, then the pairs
# that must be the same code under two names.
set -uo pipefail
W=/cx/kd
rm -rf $W && mkdir -p $W/a $W/b || exit 1
for f in cx_layer.hip cx_gemm1.hip cx_gemm2.hip cx_stage2.hip; do
  cp /cx/$f $W/a/ && cp /cx/$f $W/b/ || exit 1
done
cp /cx/next2/cx_gemm2.hip /cx/next2/cx_stage2.hip /cx/next2/cx_layer.hip $W/b/ || exit 1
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
ALL=0 bash /cx/_cx_isacmp.sh $W/a/cx_layer.s $W/b/cx_layer.s
echo "--- stage-2 bench: every kernel of a in b"
bash /cx/_cx_isacmp.sh $W/a/cx_stage2.s $W/b/cx_stage2.s
echo "--- pairs: the default push kernels of b = the destinations-ahead kernels of a, b's old-way ones = a's defaults"
K=_ZN2cx3g2pILi4ELi4ELi4ELi8ELi3ELx
P=EEEvNS_6G2ArgsE
pr() { bash /cx/_cx_isapair.sh "$1" "$K$2$P" "$3" "$K$4$P"; }
pr $W/b/cx_stage2.s 135331840 $W/a/cx_stage2.s 8725266432
pr $W/b/cx_stage2.s 137428992 $W/a/cx_stage2.s 8727363584
pr $W/b/cx_stage2.s 4430299136 $W/a/cx_stage2.s 13020233728
pr $W/b/cx_stage2.s 4432396288 $W/a/cx_stage2.s 13022330880
pr $W/b/cx_stage2.s 8725266432 $W/a/cx_stage2.s 135331840
pr $W/b/cx_stage2.s 8727363584 $W/a/cx_stage2.s 137428992
pr $W/b/cx_stage2.s 13020233728 $W/a/cx_stage2.s 4430299136
pr $W/b/cx_stage2.s 13022330880 $W/a/cx_stage2.s 4432396288
pr $W/b/cx_layer.s 135331840 $W/a/cx_stage2.s 8725266432
pr $W/b/cx_layer.s 8725266432 $W/a/cx_layer.s 135331840
echo "--- b's layer: register use of the push kernels"
for k in $(grep -oE '^_ZN2cx3g2pIL[A-Za-z0-9_]*:' $W/b/cx_layer.s | tr -d ':' | sort -u); do
  awk -v F="$k" 'index($0, F ":") == 1 { on = 1 } on && /^\.Lfunc_end/ { t = 1 } t && /NumVgprs:|ScratchSize:/ { printf "%s ", $0; if (++c >= 2) exit }' $W/b/cx_layer.s
  echo " $k"
done
echo "===DPREISA_DONE"
