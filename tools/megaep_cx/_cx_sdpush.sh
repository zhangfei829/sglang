#!/bin/bash
# In fizhang-cx, under the chain's gate (XCMD, XDEV=0+1+2+3): do SDMA peer copies and CU remote stores share one
# egress limit? Builds /cx/kl/cx_sdma from /cx/cx_sdma.hip when it changed, then (each line 5 timed rounds):
#   a small run of both first (4 MB copies + 16 MB push a peer), then copies alone (64 MB a peer), the push alone
#   (256 MB a peer), both, and both with 3 copy streams a peer
set -uo pipefail
ulimit -c 0
mkdir -p /cx/kl && cd /cx/kl || exit 1
cp /cx/cx_sdma.hip . && sed -i 's/\x0d//' cx_sdma.hip || exit 1
md5sum cx_sdma.hip
if [ ! -x cx_sdma ] || ! cmp -s cx_sdma.hip cx_sdma.built.hip; then
  rm -f cx_sdma.new
  hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_sdma.new cx_sdma.hip 2>&1 | grep -v warning | head -n 20
  test -x cx_sdma.new || { echo "ABORT: cx_sdma build failed"; exit 1; }
  mv cx_sdma.new cx_sdma && cp cx_sdma.hip cx_sdma.built.hip
  echo "cx_sdma built"
fi
grep -c CX_SDMAPUSH cx_sdma.built.hip
rc=0
echo "=== small: copies 4 MB + push 16 MB a peer"
CX_SDMAPUSH=16 timeout 120 ./cx_sdma 4 || { echo "ABORT: the small run failed"; exit 1; }
echo "=== copies alone, 64 MB a peer"
timeout 300 ./cx_sdma 64 || rc=$?
echo "=== push alone, 256 MB a peer"
CX_SDMAPUSH=256 timeout 300 ./cx_sdma 0 || rc=$?
echo "=== both: copies 64 MB + push 256 MB a peer"
CX_SDMAPUSH=256 timeout 300 ./cx_sdma 64 || rc=$?
echo "=== both, 3 copy streams a peer"
CX_SDMAS=3 CX_SDMAPUSH=256 timeout 300 ./cx_sdma 64 || rc=$?
echo "===SDPUSH_DONE rc=$rc"
exit $rc
