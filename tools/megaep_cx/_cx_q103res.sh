#!/bin/bash
# read-only: q103's dispatch split. _cx_q103res.sh RUNID
cd /data/fizhang-cx/runs/${1:?run id} || exit 1
for T in 1024 16384; do
  for a in "" _CXDPPROBE1 _CXDPPROBE2 _CXGPCLK1; do
    for r in 1 2 3; do
      f=ly_${T}_p0${a}_r$r.log
      [ -e "$f" ] || { echo "$f missing"; continue; }
      l=$(grep -h -E '^T [0-9]+ layer' "$f" | head -n 1 | sed -e 's/ (dedup.*//')
      echo "T $T arm ${a:-default} r$r: $l"
    done
  done
  for r in 1 2 3; do
    grep -h -E '^xsxp clocks' ly_${T}_p0_CXGPCLK1_r$r.log | sed -e "s/^/T $T r$r /"
  done
done
grep -l -E 'ABORT|FAIL|mismatch' ly_*.log
echo "===Q103RES_DONE"
