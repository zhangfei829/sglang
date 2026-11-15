#!/bin/bash
# Read-only, in a container with AITER at ${AIDIR:-/app/aiter}: where AITER's GEMM2 return scatter waits for its
# stores, and the stage-2 tile / LDS / waves-per-CU settings. Ends with ===AISRC8_DONE.
A=${AIDIR:-/app/aiter}
cd "$A" || { echo "ABORT: no $A"; exit 1; }
echo "AITER at $A: $(git rev-parse --short HEAD 2>/dev/null)"
K=aiter/ops/flydsl/kernels
fs=$(grep -l 'tensor_store_gather' $K/*.py 2>/dev/null)
[ -n "$fs" ] || { echo "ABORT: no tensor_store_gather under $A/$K"; ls $K | head -n 40; exit 1; }
for f in $fs; do
  echo "=== $f ($(wc -l < "$f") lines)"
  grep -n -E 'tensor_store_gather|tensor_wait|waves_per_eu|occupancy|num_buffers|num_stages|lds_size|allocate|SmemAllocator|def .*stage2|def compile|tile_m|tile_n|tile_k|persistent|return_scatter|n_wg|wg_per' "$f" | cut -c1-200 | head -n 160
done
echo "=== callers that pick the stage-2 config"
grep -rn -E 'tile_m *=|tile_n *=|num_stages *=|waves_per_eu *=' aiter/ops/flydsl/*.py aiter/fused_moe*.py 2>/dev/null | grep -i -E 'gfx1250|stage2|s2|mega' | cut -c1-200 | head -n 60
echo "===AISRC8_DONE $(date -Is)"
