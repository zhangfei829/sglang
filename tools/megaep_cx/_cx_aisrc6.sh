#!/bin/bash
# C3-1 host, read-only: AITER main's TDM gather-store helper (tdm_gather_shim.py) and the GEMM2 return scatter's call of
# it (mxfp4_preshuffle_gfx1250_tdm.py): the descriptor bits and the cache policy of the remote stores; the SCOPE_* /
# TH_* constants. Ends with ===AISRC6_DONE.
A=/data/fizhang-cx/aiter_main/aiter/ops/flydsl/kernels
S=$A/mega_moe_gfx1250/tdm_gather_shim.py
G=$A/mxfp4_preshuffle_gfx1250_tdm.py
echo "=== $S 100-175"
sed -n '100,175p' $S
echo "=== $S 270-330"
sed -n '270,330p' $S
echo "=== calls of tensor_store_gather / tdm_store and their cache policy in $G"
grep -nE 'tensor_store_gather|cache_policy|tdm_b_th|SCOPE_|TH_|_th\b|wait_tensor|tensor_wait' $G | cut -c1-200 | head -n 60
echo "=== SCOPE_ / TH_ constants"
grep -rnE '^(SCOPE_|TH_|CPOL)[A-Z_]* *=|^ *(SCOPE_|TH_)[A-Z_]* *=' $A/mega_moe_gfx1250 $A/*.py 2>/dev/null | cut -c1-200 | head -n 30
echo "===AISRC6_DONE $(date -Is)"
