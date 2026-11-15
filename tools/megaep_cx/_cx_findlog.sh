#!/bin/bash
# Read-only: find the queue logs that ran a pattern (PAT, default CX_S2SEQ) and print their summary lines
cd /data/fizhang-cx || exit 1
PAT=${PAT:-CX_S2SEQ}
for f in $(grep -l -e "$PAT" quietrun_old/*/*.log q*.log 2>/dev/null | head -n 8); do
  echo "=== $f"
  grep -n -e 'run dir' -e "$PAT" -e 'GEMM2 + send' -e 'local y' -e '^T=' -e 'stage 2' "$f" | head -n 60
done
echo "===FINDLOG_DONE"
