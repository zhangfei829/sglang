#!/bin/bash
# In fizhang-cx: compile /cx/cx_p2p.hip into /cx/kc3 (no run), print errors and the push kernel's VGPR / spill counts
set -uo pipefail
mkdir -p /cx/kc3 && cd /cx/kc3 || exit 1
cp /cx/cx_p2p.hip . && sed -i 's/\x0d//' cx_p2p.hip || exit 1
md5sum cx_p2p.hip
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_p2p cx_p2p.hip > cc.log 2>&1
rc=$?
grep -E 'error|VGPRs:|ScratchSize|Occupancy' cc.log | grep -v warning | head -n 30
echo "hipcc rc $rc"
echo "===P2PCC_DONE"
