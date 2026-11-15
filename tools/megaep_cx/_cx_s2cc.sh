#!/bin/bash
# In fizhang-cx, no GPU use: compile /cx/cx_stage2.hip (with /cx/cx_gemm2.hip) in /cx/kc2 with the kernel resource
# remarks; print the errors, VGPRs / spills / scratch / occupancy of the kernels whose mangled name matches PAT
# (default: the forwarder and the GEMM2 that feeds it), and how many kernels spill.
set -uo pipefail
PAT=${PAT:-(g2pILi4ELi4ELi4ELi8ELi3ELx1209008128E|3fwdILi)}
mkdir -p /cx/kc2 && cd /cx/kc2 || exit 1
for f in cx_gemm2.hip cx_stage2.hip; do cp /cx/$f $f && sed -i 's/\x0d//' $f || exit 1; done
md5sum cx_gemm2.hip cx_stage2.hip | cut -c1-8
rm -f cx_stage2
t0=$(date +%s)
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_stage2 cx_stage2.hip > cc.log 2>&1
echo "hipcc rc $? in $(( $(date +%s) - t0 )) s"
grep -E "error" cc.log | head -n 20
test -x cx_stage2 || { echo "ABORT: no binary"; exit 1; }
awk -v P="$PAT" '
  /Function Name:/ { on = 0; for (i = 1; i <= NF; i++) if (index($i, "_Z") == 1 && $i ~ P) { on = 1; nm = $i }; next }
  on && /VGPRs:/ { v = $(NF - 1) }
  on && /ScratchSize/ { sc = $(NF - 1) }
  on && /Occupancy/ { oc = $(NF - 1) }
  on && /VGPRs Spill/ { printf "%-64s VGPRs %4s spill %3s scratch %4s occ %s\n", nm, v, $(NF - 1), sc, oc; on = 0 }
' cc.log
awk '/VGPRs Spill/ && $(NF - 1) + 0 > 0 { n++ } END { printf "kernels that spill VGPRs: %d\n", n + 0 }' cc.log
echo "===S2CC_DONE"
