#!/bin/bash
# In fizhang-cx: first GEMM2 / stage-2 data, one gated run after another (both scripts wait for an idle KFD list).
set -uo pipefail
echo "=== GEMM2 single GPU"
bash /cx/_cx_g2.sh 512:0 4096:0 16384:0
echo "=== stage 2 on 4 GPUs"
bash /cx/_cx_s2.sh 512 4096 16384
echo ===CHAIN_DONE
