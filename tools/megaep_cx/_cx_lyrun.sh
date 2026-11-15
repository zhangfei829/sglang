#!/bin/bash
# layer result lines of one run (default: the newest run dir) at each size of $2 (default "512 1024 8192 16384"):
# arm log name, then the line (best and median of the layer, dispatch, GEMM1, stage 2); for the round-1 logs of the
# CX_CTS arms also the combine clock lines of the layer
d=${1:-$(ls -d /data/fizhang-cx/runs/*/ | sort | tail -n 1)}
echo "run $d"
for T in ${2:-512 1024 8192 16384}; do
  echo "--- T $T"
  for f in "$d"/ly_${T}_*.log; do
    [ -f "$f" ] || continue
    n=$(basename "$f" .log)
    l=$(grep -m1 "^T $T layer" "$f") || { echo "$n: NO LAYER LINE"; continue; }
    echo "$n: ${l#T $T layer }"
    case "$n" in
      *CTS*r1) grep '^combine clocks (layer)' "$f" | sed 's/^combine clocks (layer) /    /' ;;
    esac
  done
done
echo "===LYRUN_DONE"
