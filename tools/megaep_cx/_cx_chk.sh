#!/bin/bash
# read-only: the check and stress lines of every stage-2 and layer log of the runs given as arguments
cd /data/fizhang-cx/runs || exit 1
for d in "$@"; do
  for f in $(ls $d/s2_*.log $d/ly_*.log 2>/dev/null); do
    echo "--- $f"
    grep -h -E '^check|^stress|^ABORT|plan.*differ|mismatch' "$f" | head -n 6
  done
done
echo "===CHK_DONE"
