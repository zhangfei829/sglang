#!/bin/bash
# _cx_lytrace.py again on kept kernel traces: run directory argv[1] (host path), trace directories starting with argv[2];
# argv[3] = 1: the per-agent lines too
R=$1
M=${2:-lp_}
for d in "$R"/"$M"*; do
  [ -d "$d" ] || continue
  echo "== $(basename "$d")"
  if [ "${3:-0}" = 1 ]; then
    python3 /data/fizhang-cx/_cx_lytrace.py "$d" | grep -E 'agent|mean of 4|ABORT'
  else
    python3 /data/fizhang-cx/_cx_lytrace.py "$d" | grep -E 'across|mean of 4|ABORT'
  fi
done
echo "===RETRACE_DONE"
