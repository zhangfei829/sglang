#!/bin/bash
# In fizhang-cx under the chain's gate (XCMD, XDEV=0): build /cx/kl/cx_cumask from /cx/cx_cumask.hip when it changed,
# then run it on GPU 0 (which CUs a stream CU mask leaves a kernel)
set -uo pipefail
ulimit -c 0
cd /cx/kl || exit 1
cp /cx/cx_cumask.hip cx_cumask.new.hip && sed -i 's/\x0d//' cx_cumask.new.hip || exit 1
if ! cmp -s cx_cumask.new.hip cx_cumask.built.hip || ! test -x cx_cumask; then
  hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_cumask cx_cumask.new.hip > cm_cc.log 2>&1 || { cat cm_cc.log | head -n 20; echo "ABORT: build"; exit 1; }
  cp cx_cumask.new.hip cx_cumask.built.hip
fi
md5sum cx_cumask.built.hip | cut -c1-8
if [ -n "${BUILD_ONLY:-}" ]; then echo "built"; echo "===CMPROBE_DONE"; exit 0; fi
HIP_VISIBLE_DEVICES=0 timeout -s KILL 120 ./cx_cumask ${SPIN:-50}
echo "rc $?"
echo "===CMPROBE_DONE"
