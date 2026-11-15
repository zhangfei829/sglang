#!/bin/bash
# Read-only: where AITER's gfx1250 MXFP4 GEMM2 issues its scatter stores, what it waits on after them, its LDS size,
# waves and WGs a CU, and how its persistent workers walk tiles (in fizhang-cx)
A=${AIDIR:-/app/aiter}/aiter/ops/flydsl/kernels
K=$A/mxfp4_preshuffle_gfx1250_tdm.py
echo "=== structure keywords"
grep -n -e 'tensor_store_gather' -e 'tensor_wait' -e 'next_stage' -e 'waves_per_eu' -e 'num_waves' -e 'block_threads' \
  -e 'lds_bytes' -e 'smem_bytes' -e 'allocator' -e 'persistent_workers' -e 'num_workers' -e 'cluster_m' -e 'cluster_n' \
  -e 'mcast' -e 'grid=' -e 'block=' -e 'def _scatter' -e 'def scatter' -e 'store_y' -e 'epilogue' $K | head -n 120
echo "=== around each tensor_store_gather call"
for n in $(grep -n 'tensor_store_gather' $K | cut -d: -f1 | head -n 4); do
  echo "--- line $n"
  sed -n "$((n - 12)),$((n + 14))p" $K
done
echo "=== around each tensor_wait"
for n in $(grep -n 'tensor_wait' $K | cut -d: -f1 | head -n 6); do
  echo "--- line $n"
  sed -n "$((n - 6)),$((n + 4))p" $K
done
echo "===AIREAD2_DONE"
