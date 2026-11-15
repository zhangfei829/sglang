#!/bin/bash
# read-only: the layer and AITER lines of the runs named in quietrun_*.log (or QLOG), in run order
cd /data/fizhang-cx || exit 1
for d in $(grep -h -o 'run dir /cx/runs/[0-9_]*' ${QLOG:-quietrun_*.log} 2>/dev/null | sed -e 's|.*/||' | sort -u); do
  echo "=== $d"
  for f in $(ls runs/$d/ly_*.log runs/$d/ai_*.log 2>/dev/null); do
    b=$(basename $f .log)
    case $b in
      ly_*) l=$(grep -h -E '^T [0-9]+ layer' "$f" | head -n 1 | sed -e 's/ (dedup.*//') ;;
      ai_*) l=$(grep -h -E '^(min_us|median_us|per_layer_us) ' "$f" | tr -s ' ' | tr '\n' ' ') ;;
    esac
    echo "$b: $l"
  done
done
echo "===OLDQ_DONE"
