#!/bin/bash
# Print the summary part of every quietrun log in a directory (default /data/fizhang-cx/quietrun_q21a), plus the job
# headers, the check / abort lines, and the foreign-holder verdicts. Read-only.
D=${1:-/data/fizhang-cx/quietrun_q21a}
[ -d "$D" ] || { echo "ABORT: no $D"; exit 1; }
for f in $(ls "$D"/quietrun_*.log | sort -V); do
  echo "##### $f ($(wc -l < "$f") lines)"
  awk '
    /^=== [0-9]+\. / { print; next }
    /^run dir / { print; next }
    /ABORT|FAIL|Error|error:|timed out|TIMEOUT/ { print "!! " $0; next }
    /foreign KFD holder|max KFD holders/ { print; next }
    /^=== summary/ { s = 1 }
    s { print }
    /^===SUM_DONE/ { s = 0 }
  ' "$f"
done
echo "===QSUM_DONE $(date -Is)"
