#!/bin/bash
# read-only: the stage-2 lines of the runs named in quietrun_*.log (or QLOG), in run order: summaries, the kernel
# rank 0 ran, timing-probe lines, and anything that failed
cd /data/fizhang-cx || exit 1
for d in $(grep -h -o 'run dir /cx/runs/[0-9_]*' ${QLOG:-quietrun_*.log} 2>/dev/null | sed -e 's|.*/||' | sort -u); do
  echo "=== $d"
  for f in $(ls runs/$d/s2_*.log 2>/dev/null); do
    echo "--- $(basename $f .log)"
    grep -h -E '^T [0-9]+ pol [0-9]+:|^rank 0 persistent|^g2 ts|ABORT|FAIL|mismatch|error' "$f" | head -n ${N:-40}
  done
done
echo "===S2Q_DONE"
