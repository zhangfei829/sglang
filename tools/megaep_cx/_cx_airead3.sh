#!/bin/bash
# Read-only: the cache policy and other operands AITER's TDM gather store passes (in fizhang-cx)
A=${AIDIR:-/app/aiter}/aiter/ops/flydsl/kernels
S=$A/mega_moe_gfx1250/tdm_gather_shim.py
K=$A/mxfp4_preshuffle_gfx1250_tdm.py
echo "=== shim: def lines and policy words"
grep -n -e 'def ' -e 'cache' -e 'cpol' -e 'policy' -e 'scope' -e 'nt=' -e 'tensor_store' -e 'rocdl\.' $S | head -n 60
echo "=== shim: tensor_store_gather body"
n=$(grep -n 'def tensor_store_gather' $S | head -n 1 | cut -d: -f1)
[ -n "$n" ] && sed -n "${n},$((n + 40))p" $S
echo "=== GEMM2 kernel: policy words"
grep -n -e 'cache_policy' -e 'cpol' -e 'scope' -e 'nontemporal' -e 'SCOPE' $K | head -n 40
echo "===AIREAD3_DONE"
