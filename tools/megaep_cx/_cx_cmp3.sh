#!/bin/bash
# Mine vs AITER's "00" variant (no RMSNorm, no residual) in the runs given: a line per T and run, my layer best and
# median, AITER's per_layer_us (median of its iterations / 4 layers) and min_us / 4
cd /data/fizhang-cx/runs || exit 1
for T in 512 1024 2048 4096 8192 16384; do
  for R in "$@"; do
    m=$(grep -h "^T $T layer" "$R"/ly_"$T"_*.log 2>/dev/null | head -n 1 |
        sed -E 's/^T [0-9]+ layer ([0-9.]+) us \(median ([0-9.]+)\).*/\1 \2/')
    a=$(awk '/AINN variant norm=0 residual=0/ { on = 1 }
             on && /^min_us/ { mn = $2 }
             on && /^per_layer_us/ { pl = $2 }
             on && /AINN end/ { printf "%.1f %.1f", pl, mn / 4; exit }' "$R"/ai_"$T"_r1.log 2>/dev/null)
    echo "T=$T $R | mine best/median: ${m:-MISSING} | AITER 00 per_layer, min/4: ${a:-MISSING}"
  done
done
echo "===CMP3_DONE"
