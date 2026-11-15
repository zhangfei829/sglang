#!/bin/bash
# every layer result line at each size of $1 (default "512 1024 2048") across the runs, oldest run first:
# run id, arm log name, then the line (best and median of the layer, dispatch, GEMM1, stage 2)
for T in ${1:-512 1024 2048}; do
  echo "--- T $T"
  for d in $(ls -d /data/fizhang-cx/runs/*/ | sort); do
    for f in "$d"ly_${T}_*.log; do
      [ -f "$f" ] || continue
      l=$(grep -m1 "^T $T layer" "$f") || continue
      echo "$(basename "$d") $(basename "$f" .log): ${l#T $T layer }"
    done
  done
done
echo "===LYGREP_DONE"
