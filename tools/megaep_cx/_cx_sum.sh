#!/bin/bash
# Timing lines of a chain run, one per log: _cx_sum.sh [RUN DIR] (default: the newest under /cx/runs)
R=${1:-/cx/runs/$(ls -t /cx/runs | head -n 1)}
[ -d "$R" ] || R=/cx/runs/$R
for f in "$R"/*.log; do
  grep -E '^T [0-9]+ ' "$f" | grep -v ': rows ' | sed "s|^|$(basename "$f" .log): |"
done
echo "===SUM_DONE $R"
