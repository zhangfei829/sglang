#!/bin/bash
# In fizhang-cx, no GPU use: compile SRC (default /cx/cx_gemm2.hip) in /cx/kc with the kernel resource remarks; print
# the errors and, for the kernels whose mangled name contains PAT (default the 4-wave 256x128 ns3 config), VGPRs,
# spills, scratch and occupancy.
set -uo pipefail
SRC=${SRC:-/cx/cx_gemm2.hip}
PAT=${PAT:-g2pILi(4ELi4ELi4ELi8ELi3|8ELi4ELi4ELi8ELi4|8ELi4ELi4ELi4ELi4)E}
mkdir -p /cx/kc && cd /cx/kc || exit 1
cp "$SRC" cx_gemm2.hip && sed -i 's/\x0d//' cx_gemm2.hip || exit 1
md5sum cx_gemm2.hip | cut -c1-8
rm -f cx_gemm2
t0=$(date +%s)
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_gemm2 cx_gemm2.hip > cc.log 2>&1
echo "hipcc rc $? in $(( $(date +%s) - t0 )) s"
grep -E "error" cc.log | head -n 20
test -x cx_gemm2 || { echo "ABORT: no binary"; exit 1; }
awk -v P="$PAT" '
  /Function Name:/ { on = 0; for (i = 1; i <= NF; i++) if (index($i, "_ZN") == 1 && $i ~ P) { on = 1; nm = $i }; next }
  on && /VGPRs:/ { v = $(NF - 1) }
  on && /ScratchSize/ { sc = $(NF - 1) }
  on && /Occupancy/ { oc = $(NF - 1) }
  on && /VGPRs Spill/ { printf "%-64s VGPRs %4s spill %3s scratch %4s occ %s\n", nm, v, $(NF - 1), sc, oc; on = 0 }
' cc.log
echo "===G2CC_DONE"
