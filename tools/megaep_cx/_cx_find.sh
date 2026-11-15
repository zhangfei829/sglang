#!/bin/bash
# read-only: run logs under /data/fizhang-cx/runs (and the top-level logs) that contain PAT; prints each file and up
# to N (default 8) of its lines matching SHOW (default PAT)
cd /data/fizhang-cx || exit 1
: "${PAT:?PAT}"
for f in $(grep -l -E "$PAT" runs/*/*.log *.log quietrun_old/*/*.log 2>/dev/null | sort); do
  echo "=== $f"
  grep -h -E "${SHOW:-$PAT}" "$f" | head -n "${N:-8}"
done
echo "===FIND_DONE"
