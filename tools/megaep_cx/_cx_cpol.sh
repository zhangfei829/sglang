#!/bin/bash
# In fizhang-cx, no GPU use: assemble /cx/cx_cpol.hip and print its async-to-LDS loads and TDM stores (the cpol
# immediates 0, 1, 8, 16, 24 in that order)
set -uo pipefail
mkdir -p /cx/kc3 && cd /cx/kc3 || exit 1
cp /cx/cx_cpol.hip . && sed -i 's/\x0d//' cx_cpol.hip || exit 1
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -S --cuda-device-only -o cx_cpol.s cx_cpol.hip > cc.log 2>&1
echo "rc $?"
head -n 20 cc.log
grep -n -E "global_load_async|tensor_store_from_lds" cx_cpol.s
echo "===CPOL_DONE"
