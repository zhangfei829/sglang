#!/bin/bash
# Read-only, in a container with AITER at ${AIDIR:-/app/aiter}: the LDS layout of the GEMM2 epilogue staging (does
# it share the input arena?) and the return scatter with its waits. Ends with ===AISRC9_DONE.
A=${AIDIR:-/app/aiter}
G=$A/aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py
[ -s "$G" ] || { echo "ABORT: no $G"; exit 1; }
echo "=== $G 415-520"
sed -n '415,520p' "$G"
echo "=== scatter call sites and nearby waits"
grep -n -E 'tensor_store_gather\(|tensor_wait\(|ARENA|C_LDS|c_lds|out_lds|STORE_OFF|scatter_groups|SCATTER_GROUP_ROWS' "$G" | cut -c1-200
n=$(grep -n 'tensor_store_gather(' "$G" | tail -n 1 | cut -d: -f1)
[ -n "$n" ] || { echo "ABORT: no call"; exit 1; }
echo "=== $G $((n - 90))-$((n + 40))"
sed -n "$((n - 90)),$((n + 40))p" "$G"
echo "===AISRC9_DONE $(date -Is)"
