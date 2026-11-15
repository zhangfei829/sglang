#!/bin/bash
# In fizhang-cx, under the chain's gate (XCMD, XDEV=0,1,2,3): build /cx/kl/cx_sdma from /cx/cx_sdma.hip when it
# changed, then run it with this script's arguments (MB_PER_PEER) once for each entry S:CH:BUSY of SDMAC (CX_SDMAS,
# CX_SDMACH, CX_SDMABUSY; default 1:0:0)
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
rc=0
for c in ${SDMAC:-1:0:0}; do
  s=${c%%:*}; r=${c#*:}; ch=${r%%:*}; b=${r#*:}
  CX_SDMAS=$s CX_SDMACH=$ch CX_SDMABUSY=$b timeout 600 ./cx_sdma "$@" || rc=$?
done
exit $rc
