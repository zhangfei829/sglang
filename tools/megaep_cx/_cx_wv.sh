#!/bin/bash
# In fizhang-cx, under the chain's gate (XCMD, one device): build /cx/kwv/cx_wv from /cx/next2/cx_wv.hip when it
# changed, then run it with this script's arguments ([steps])
set -uo pipefail
ulimit -c 0
mkdir -p /cx/kwv && cd /cx/kwv || exit 1
cp /cx/next2/cx_wv.hip . && sed -i 's/\x0d//' cx_wv.hip || exit 1
md5sum cx_wv.hip
if [ ! -x cx_wv ] || ! cmp -s cx_wv.hip cx_wv.built.hip; then
  rm -f cx_wv.new
  hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_wv.new cx_wv.hip > build.log 2>&1
  test -x cx_wv.new || { grep -m 20 error build.log; echo "ABORT: cx_wv build failed"; exit 1; }
  mv cx_wv.new cx_wv && cp cx_wv.hip cx_wv.built.hip
  echo "cx_wv built"
fi
sed 's/.*remark: //' build.log | sed 's/ \[-Rpass.*//' | grep -E 'Function Name|VGPRs:|ScratchSize|Occupancy' | tr '\n' ' ' |
  sed 's/Function Name/\nFunction Name/g'
echo
[ "${BUILDONLY:-0}" = 1 ] && { echo "===WVB_DONE"; exit 0; }
./cx_wv "$@"
