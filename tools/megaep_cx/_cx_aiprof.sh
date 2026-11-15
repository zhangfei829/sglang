#!/bin/bash
# C-rack host, read only: the AITER bench's kernel profile tables in the q14 runs (16K and 512), as the bench printed them.
cd /data/fizhang-cx || exit 1
for d in runs/1113_170325 runs/1113_170600; do
  for f in $d/ai_16384_r1.log $d/ai_512_r1.log; do
    [ -f "$f" ] || continue
    echo "=== $f"
    grep -nE 'lost kernel|events_complete|device_us_per_layer|total_self_device_us|per_layer_us' "$f"
    awk '/mega_moe kernel profile \[/{p=1} /mega_moe kernel profile summary/{p=0} p' "$f" | cut -c1-40,110-200 | head -n 40
  done
done
echo "===AIPROF_DONE $(date -Is)"
