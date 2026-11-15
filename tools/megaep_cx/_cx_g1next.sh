#!/bin/bash
# No GPU use: the standalone cx_gemm1 from /cx/next/cx_gemm1.hip built in KD (default /cx/kg1n) with the chain's
# flags, the VGPRs of tail selections 6 and 15-21, the kernels that spill to scratch in it and in
# /cx/cx_gemm1.hip (built in OD, default /cx/kg1o; a spill only the new one has aborts), then the ISA of both, every
# kernel compared (_cx_isacmp.sh).
set -uo pipefail
KD=${KD:-/cx/kg1n}
OD=${OD:-/cx/kg1o}
mkdir -p "$KD" "$OD" || exit 1
cp /cx/next/cx_gemm1.hip "$KD"/cx_gemm1.hip && sed -i 's/\x0d//' "$KD"/cx_gemm1.hip || exit 1
cp /cx/cx_gemm1.hip "$OD"/cx_gemm1.hip && sed -i 's/\x0d//' "$OD"/cx_gemm1.hip || exit 1
md5sum "$OD"/cx_gemm1.hip "$KD"/cx_gemm1.hip
HIPCC="hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage"
spills() {
  sed 's/.*remark: //' "$1" | awk '
    /^Function Name:/ { nm = $3; next }
    /^ *ScratchSize/ { n++; if ($(NF - 1) != "0") print "SCRATCH", nm, $(NF - 1) }
    END { if (n == 0) print "NO_RESOURCE_LINES" }' | sort
}
t0=$(date +%s)
(cd "$KD" && $HIPCC -o cx_gemm1 cx_gemm1.hip > build.log 2>&1) || {
  grep -m 20 error "$KD"/build.log
  echo "ABORT: build"
  exit 1
}
echo "build $(($(date +%s) - t0)) s"
TSW=$((4096 | 67108864 | 1073741824 | 2147483648))
TL=$((TSW | 524288 | 2097152))
WA=68719476736
WR=137438953472
re="Lx($TSW|$((TSW | WA))|$((TSW | WR))|$((TSW | WA | WR))|$TL|$((TL | WA))|$((TL | WR))|$((TL | WA | WR)))E"
echo "tail selections 6, 15-21: $re"
sed 's/.*remark: //' "$KD"/build.log | awk -v re="$re" '
  /^Function Name:/ { nm = $3; next }
  /^ *VGPRs:/ { vg = $2 }
  /^ *ScratchSize/ { if (nm ~ re) printf "%s vgpr %s scratch %s\n", nm, vg, $(NF - 1) }'
(cd "$KD" && $HIPCC --cuda-device-only -S -o cx_gemm1.s cx_gemm1.hip > build_s.log 2>&1) || { echo "ABORT: new -S"; exit 1; }
(cd "$OD" && $HIPCC --cuda-device-only -S -o cx_gemm1.s cx_gemm1.hip > build_s.log 2>&1) || { echo "ABORT: old -S"; exit 1; }
spills "$OD"/build_s.log > "$OD"/spills.txt
spills "$KD"/build.log > "$KD"/spills.txt
echo "old spills:"
cat "$OD"/spills.txt
echo "new spills:"
cat "$KD"/spills.txt
grep -q NO_RESOURCE_LINES "$OD"/spills.txt "$KD"/spills.txt && { echo "ABORT: no resource lines"; exit 1; }
nnew=$(comm -13 "$OD"/spills.txt "$KD"/spills.txt | wc -l)
[ "$nnew" = 0 ] || { echo "ABORT: $nnew spills only in the new build"; comm -13 "$OD"/spills.txt "$KD"/spills.txt; }
echo "isa lines old $(wc -l < "$OD"/cx_gemm1.s) new $(wc -l < "$KD"/cx_gemm1.s)"
PAT=_ZN2cx bash /cx/_cx_isacmp.sh "$OD"/cx_gemm1.s "$KD"/cx_gemm1.s
echo "===G1NEXT_DONE $(date -Is)"
