#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of cx_layer.hip with /cx/next2's cx_gemm1.hip and cx_layer.hip at
# G1P_PART=PART (default 1); in g1fourp: its length, where its scratch accesses are (line offsets from the function
# start, with the number of WMMAs before each) and the offsets of its first and last WMMA and of its branches back
set -uo pipefail
W=/cx/kq/s
PART=${PART:-1}
rm -rf $W && mkdir -p $W || exit 1
for f in cx_gemm2.hip cx_stage2.hip; do cp /cx/$f $W/ || exit 1; done
for f in cx_layer.hip cx_gemm1.hip; do cp /cx/next2/$f $W/ || exit 1; done
sed -i 's/\x0d//' $W/*.hip
cd $W || exit 1
hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -DG1P_PART=$PART ${XDEF:-} -S -o x.s cx_layer.hip > dev.log 2>&1
echo "device rc=$?"
grep -E 'error' dev.log | head -n 5
k=$(grep -oE '^_Z[A-Za-z0-9_]*g1fourp[A-Za-z0-9_]*:' x.s | head -n 1 | tr -d ':')
echo "kernel $k"
awk -v k="$k:" 'index($0, k) == 1 {on = 1; n = 0; next} on && /^[ \t]*s_endpgm/ {print "end at " n; exit} on {n++; print n "\t" $0}' x.s > body.txt
wc -l body.txt
echo "--- WMMAs: count, first, last"
grep -cE 'v_wmma' body.txt
grep -E 'v_wmma' body.txt | head -n 1 | cut -f 1
grep -E 'v_wmma' body.txt | tail -n 1 | cut -f 1
echo "--- scratch accesses: offset, WMMAs before it, instruction"
awk '/v_wmma/ {w++} /scratch_(load|store)/ {print $1, w + 0, $2, $3, $4, $5}' body.txt | head -n 80
echo "--- the first uses of each reloaded register (CTX=1: the 3 lines after every scratch access)"
if [ "${CTX:-0}" = 1 ]; then
  grep -A 3 -E 'scratch_(load|store)' body.txt | sed 's/[[:space:]]\+/ /g' | head -n 200
fi
echo "--- branches: offset, instruction"
grep -E 's_cbranch|s_branch' body.txt | sed 's/[[:space:]]\+/ /g' | head -n 60
echo "===G1PSPILL_DONE"
