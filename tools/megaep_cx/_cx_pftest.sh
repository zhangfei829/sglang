#!/bin/bash
# In fizhang-cx, compile only (no GPU): build /cx/cx_pftest.hip once per form in PFT (default T1 .. T4) for gfx1250
# and print the prefetch instructions in each one's assembly, or the first compiler errors
set -uo pipefail
d=/tmp/cx_pftest
mkdir -p $d && cd $d || exit 1
cp /cx/cx_pftest.hip . && sed -i 's/\x0d//' cx_pftest.hip || exit 1
md5sum cx_pftest.hip
for t in ${PFT:-T1 T2 T3 T4}; do
  rm -f ./*.s
  if hipcc -O3 -std=c++17 --offload-arch=gfx1250 -D$t --save-temps -c cx_pftest.hip -o pf_$t.o > build_$t.log 2>&1; then
    s=$(ls ./*gfx1250*.s 2>/dev/null | head -n 1)
    if [ -z "$s" ]; then
      echo "$t: built, no gfx1250 assembly file"
      continue
    fi
    n=$(grep -ciE 'prefetch' "$s")
    echo "$t: built, $n assembly lines with prefetch:"
    grep -iE 'prefetch' "$s" | grep -vE '^\s*;' | head -n 6
  else
    echo "$t: build failed:"
    grep -m 4 -iE 'error' build_$t.log
  fi
done
echo "===PFTEST_DONE"
