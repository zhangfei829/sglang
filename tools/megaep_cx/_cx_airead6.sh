#!/bin/bash
# C1 host, read only: where AITER's gfx1250 a4w4 GEMM2 (EP scatter epilogue) sets its LDS size, waves, occupancy and
# its store waits
C=fizhang-cx
docker exec $C bash -lc 'cd /app/aiter 2>/dev/null || exit 3; F=$(grep -rl --include=*.py -e "gfx1250_tdm" . | head -n 20); echo "$F"; for f in $(echo "$F" | grep -E "preshuffle|scatter|moe" | head -n 6); do echo "=== $f $(wc -l < $f)"; grep -nE "waves_per_eu|occupancy|num_warps|NUM_WARPS|block_size|lds_size|smem|LDS_BYTES|tensor_wait|s_wait_tensorcnt|scatter|cluster|num_stages|stages *=" $f | head -n 60; done'
echo "===AIREAD6_DONE"
