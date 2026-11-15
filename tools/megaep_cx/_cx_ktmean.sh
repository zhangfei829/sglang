#!/bin/bash
# the "mean of 4" line of every kernel trace (lp_*.kt) in the run directories given
for d in "$@"; do
  for f in "$d"/lp_*.kt; do
    [ -f "$f" ] || continue
    echo "$(basename "$f" .kt): $(grep -E '^mean of 4' "$f")"
  done
done
echo "===KTMEAN_DONE"
