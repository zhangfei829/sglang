#!/bin/bash
# the forwarder timing line of rank 0 and the stage 2 line of each arm at T (default 16384) in run RUN (default: latest)
cd /data/fizhang-cx/runs || exit 1
RUN=${RUN:-$(ls -1d 1114_* | tail -n 1)}
T=${T:-16384}
echo "run $RUN"
for f in "$RUN"/*.log; do
  grep -q "^T $T pol" "$f" || continue
  echo "== $(basename "$f")"
  grep -E "^T $T pol|^fwd ts rank 0" "$f" | grep -A1 "^T $T pol" | head -n 2
done
echo "===TSFIND_DONE"
