#!/bin/bash
# AITER's kernel profile tables in run $1 (its ai_<T>_r*.log), only the T values given after it if any:
# a line a kernel, the name's first 64 characters, avg_us and calls
R=/data/fizhang-cx/runs/$1
shift
for f in "$R"/ai_*_r*.log; do
  t=$(basename "$f" | cut -d_ -f2)
  if [ $# -gt 0 ]; then
    hit=0
    for w in "$@"; do [ "$w" = "$t" ] && hit=1; done
    [ $hit = 1 ] || continue
  fi
  echo "=== $f"
  grep -E 'AINN variant|^ +(mxfp4|ep_|tdm_|void|at::)|device_us_per_layer|^per_layer_us' "$f" |
    sed -E 's/^ +//' |
    awk '/^(mxfp4|ep_|tdm_|void|at::)/ { n = NF; printf "  %-64.64s %10s %6s\n", $0, $(n-5), $(n-4); next } { print }'
done
echo "===AIKTAB_DONE"
