#!/bin/bash
# The AITER tables of the given run dirs (host paths under /data/fizhang-cx/runs, or /cx/runs inside the container),
# without the JIT / config / warning chatter. Read-only. _cx_aisum.sh RUN...
for r in "$@"; do
  d=/data/fizhang-cx/runs/$r
  [ -d "$d" ] || d=/cx/runs/$r
  [ -d "$d" ] || { echo "ABORT: no run dir $r"; continue; }
  n=0
  for f in $(ls "$d" | grep -E '^ai_.*\.log$' | sort -V); do
    n=$((n + 1))
    echo "##### $r/$f"
    grep -vE '^\[aiter\]|^W[0-9]{4} |NUMA balancing|^\{"name"|_warn_once|UserWarning' "$d/$f" | grep -vE '^\s*$' | tail -n 14 | cut -c1-200
  done
  [ "$n" -gt 0 ] || { echo "ABORT: no ai_*.log in $d"; ls "$d" | head -n 30; }
done
echo "===AISUM_DONE $(date -Is)"
