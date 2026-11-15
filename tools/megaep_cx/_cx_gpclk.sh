#!/bin/bash
# read-only: the xsxp clock lines of the newest run that has CX_GPCLK cells (or run $1)
cd /data/fizhang-cx/runs || exit 1
d=${1:-$(ls -td */ | while read -r x; do ls "$x" | grep -q CXGPCLK1 && { echo "${x%/}"; break; }; done)}
echo "run $d"
for f in $(ls "$d" | grep CXGPCLK1 | sort -t_ -k2,2n); do
  grep -h -E '^xsxp clocks' "$d/$f" | sed -e "s/^/${f%.log} /"
done
echo "===GPCLK_DONE"
