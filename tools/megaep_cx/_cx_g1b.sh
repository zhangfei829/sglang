#!/bin/bash
# In fizhang-cx, no GPU use: the standalone GEMM1 binary from /cx/next2/cx_gemm1.hip in /cx/$1 (default kg77), with
# the resource usage of the main kernels whose P (decimal) is in PS
set -uo pipefail
D=/cx/${1:-kg77}
PS=${PS:-3290959904 3290959912 3290968096 3290976288 3290968098 3290976290 3290959906}
mkdir -p $D || exit 1
cp /cx/next2/cx_gemm1.hip $D/cx_gemm1.hip || exit 1
sed -i 's/\x0d//' $D/cx_gemm1.hip
md5sum $D/cx_gemm1.hip
cd $D || exit 1
t0=$(date +%s)
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage -o cx_gemm1 cx_gemm1.hip > build.log 2>&1
echo "build rc=$? in $(($(date +%s) - t0)) s"
grep -m 10 error build.log
for p in $PS; do
  sed 's/.*remark: //' build.log | grep -A 14 -E "Function Name: _Z[A-Za-z0-9_]*g1kILi8ELi4ELi4ELi8ELi4ELx${p}E" |
    grep -E 'Function Name|VGPRs:|ScratchSize' | sed 's/ \[-Rpass.*//' | tr '\n' ' '
  echo
done
ls -la $D/cx_gemm1
echo "===G1B_DONE"
