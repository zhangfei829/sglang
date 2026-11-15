#!/bin/bash
# read-only: every run of the current queue (quietrun_*.log in /data/fizhang-cx, or in dir $1), each through
# _cx_lyres.sh (ARMGREP passed on), then the CX_GPCLK cells' xsxp clocks of the runs that have them
d=${1:-/data/fizhang-cx}
for id in $(grep -h -o -E 'run dir /cx/runs/[0-9_]+' "$d"/quietrun_*.log | sed -e 's|.*/||' | sort -u); do
  echo "##### run $id"
  bash /data/fizhang-cx/_cx_lyres.sh "$id"
  ls /data/fizhang-cx/runs/"$id" | grep -q CXGPCLK1 && bash /data/fizhang-cx/_cx_gpclk.sh "$id"
done
echo "===QRES_DONE"
