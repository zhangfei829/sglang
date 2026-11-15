#!/bin/bash
# In fizhang-cx, no GPU use: build SRC (default /cx/next/cx_gemm2.hip) in KD (default /cx/knext, away from the chain's
# /cx/k) with the chain's flags, refuse on any scratch, print VGPRs and scratch of the g2p kernels, then the
# instruction mix of the named kernels (_cx_g2isa.sh on the same source).
set -uo pipefail
SRC=${SRC:-/cx/next/cx_gemm2.hip}
KD=${KD:-/cx/knext}
mkdir -p "$KD" && cd "$KD" || exit 1
cp "$SRC" cx_gemm2.hip && sed -i 's/\x0d//' cx_gemm2.hip
md5sum cx_gemm2.hip
t0=$(date +%s)
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_gemm2 cx_gemm2.hip > build2.log 2>&1 || {
  grep -m 20 error build2.log
  echo "ABORT: build"
  exit 1
}
echo "build $(($(date +%s) - t0)) s"
sed 's/.*remark: //' build2.log | awk '
  /^Function Name:/ { nm = $3; next }
  /^ *VGPRs:/ { vg = $2 }
  /^ *ScratchSize/ { if (nm ~ /g2p/) printf "%s vgpr %s scratch %s\n", nm, vg, $3 }'
nsc=$(sed 's/.*remark: //' build2.log | grep -cE '^ *ScratchSize')
nsp=$(sed 's/.*remark: //' build2.log | grep -E '^ *ScratchSize' | grep -cvE ': 0 \[')
echo "kernels $nsc, with scratch $nsp"
[ "$nsc" -gt 0 ] || { echo "ABORT: no resource remarks"; exit 1; }
[ "$nsp" = 0 ] || { echo "ABORT: scratch"; exit 1; }
SRC="$KD/cx_gemm2.hip" KD="$KD" bash /cx/_cx_g2isa.sh "$@"
