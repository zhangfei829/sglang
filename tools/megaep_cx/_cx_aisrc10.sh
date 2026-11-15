#!/bin/bash
# Read-only, in a container with AITER at ${AIDIR:-/app/aiter}: how grouped_moe_gfx1250 builds the stage-2 (EP
# scatter) kernel: tile, num_buffers, waves, persistent workers, and the LDS arena the kernel reports.
# Ends with ===AISRC10_DONE.
A=${AIDIR:-/app/aiter}
G=$A/aiter/ops/flydsl/grouped_moe_gfx1250.py
K=$A/aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py
[ -s "$G" ] || { echo "ABORT: no $G"; exit 1; }
echo "=== $G 1330-1365"
sed -n '1330,1365p' "$G"
echo "=== $G 1505-1540"
sed -n '1505,1540p' "$G"
echo "=== num_buffers / persistent / waves / enable_ep_scatter in $G"
grep -n -E 'num_buffers|persistent_workers|m_warp|n_warp|enable_ep_scatter|waves_per_eu|_pw|num_cu|cu_count' "$G" | cut -c1-180 | head -n 80
echo "=== kernel attributes in $K"
grep -n -E 'waves_per_eu|amdgpu-waves|launch_bounds|max_workgroup|occupancy|"arena"|lds_bytes|dynamic_shared|smem' "$K" | cut -c1-180 | head -n 40
echo "===AISRC10_DONE $(date -Is)"
