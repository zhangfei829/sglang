#!/bin/bash
# C1 host, read only: AITER's gfx1250 TDM GEMM kernel file(s) used for the a4w4 MoE GEMM2 with the EP scatter
# epilogue: occupancy / waves / LDS / buffer count / store waits around the scatter
C=fizhang-cx
docker exec $C bash -lc 'cd /app/aiter 2>/dev/null || exit 3; find . -name "*gfx1250*tdm*.py" -o -name "*preshuffle*1250*.py" | head -n 20; for f in $(find . -name "*preshuffle*gfx1250*tdm*.py" | head -n 3); do echo "=== $f $(wc -l < $f)"; grep -nE "waves_per_eu|occupancy|num_warps|m_warp|n_warp|num_buffers|lds_|LDS|tensor_wait|scatter|ep_|wg_per_cu|launch|grid" $f | head -n 120; done'
echo "===AIREAD7_DONE"
