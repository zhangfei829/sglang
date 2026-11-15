#!/bin/bash
# In fizhang-cx, under the chain's gate (XCMD, XDEV=0): build /cx/kl/cx_cumap from /cx/cx_cumap.hip when it changed,
# then run it once (GPU 0 only)
set -uo pipefail
ulimit -c 0
mkdir -p /cx/kl && cd /cx/kl || exit 1
cp /cx/cx_cumap.hip . && sed -i 's/\x0d//' cx_cumap.hip || exit 1
md5sum cx_cumap.hip
if [ ! -x cx_cumap ] || ! cmp -s cx_cumap.hip cx_cumap.built.hip; then
  rm -f cx_cumap.new
  hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_cumap.new cx_cumap.hip 2>&1 | grep -v warning | head -n 20
  test -x cx_cumap.new || { echo "ABORT: cx_cumap build failed"; exit 1; }
  mv cx_cumap.new cx_cumap && cp cx_cumap.hip cx_cumap.built.hip
  echo "cx_cumap built"
fi
timeout 120 ./cx_cumap
