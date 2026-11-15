#!/bin/bash
# In fizhang-cx: device assembly of /cx/<src>.hip -> /cx/k/<src>.s (no GPU use).
set -uo pipefail
SRC=${1:-cx_gemm1}
mkdir -p /cx/k && cd /cx/k
cp /cx/$SRC.hip . && sed -i 's/\x0d//' $SRC.hip
hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o $SRC.s $SRC.hip 2>&1 | grep -E 'error' | head -20
ls -la $SRC.s
echo ===DONE
