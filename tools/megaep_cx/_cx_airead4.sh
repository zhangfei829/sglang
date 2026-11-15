#!/bin/bash
# Read-only: how flydsl / AITER fill TDM descriptor groups 2 and 3 for a plain (non-gather) 2D tile op (in fizhang-cx)
R=${AIDIR:-/app/aiter}
F=$(python3 -c 'import flydsl, os; print(os.path.dirname(flydsl.__file__))' 2>/dev/null)
echo "flydsl at ${F:-?}"
for d in "$F" "$R/aiter/ops/flydsl"; do
  [ -n "$d" ] && [ -d "$d" ] || continue
  echo "=== $d: tensor_dim2 / tile_dim2 / dgroup2 / dgroup3"
  grep -rn --include=*.py -e 'tensor_dim2' -e 'tile_dim2' -e 'dgroup2 *=' -e 'dgroup3 *=' -e 'tensor_dim3' "$d" | head -n 40
done
echo "===AIREAD4_DONE"
