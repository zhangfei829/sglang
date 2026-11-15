#!/bin/bash
# In fizhang-cx, no GPU use: compile /cx/next2/vg_test.hip for gfx1250, print each kernel's VGPRs / scratch / occupancy
set -uo pipefail
D=/cx/kvg
mkdir -p $D || exit 1
cp /cx/next2/vg_test.hip $D/ && sed -i 's/\x0d//' $D/vg_test.hip || exit 1
cd $D || exit 1
hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -c -Rpass-analysis=kernel-resource-usage -o vg.o vg_test.hip > b.log 2>&1
echo "rc=$?"
grep -m 10 -E 'error' b.log
sed 's/.*remark: //' b.log | sed 's/ \[-Rpass.*//' | grep -E 'Function Name|VGPRs|ScratchSize|Occupancy|Spill'
hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o vg.s vg_test.hip > s.log 2>&1
echo "asm rc=$? wmma $(grep -c v_wmma vg.s) set_vgpr_msb $(grep -c s_set_vgpr_msb vg.s) scratch $(grep -c scratch_ vg.s)"
grep -m 5 -E '\.vgpr_count|vgpr_limit|NumVgprs' vg.s
echo "===VGT_DONE"
