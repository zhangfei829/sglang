#!/bin/bash
# C3-1 host, read-only: the q19c queue's results. Per job: the build lines, each run's timing / check / stress lines;
# then the whole log of the run job 3 stopped at. Ends with ===Q19SHOW_DONE.
cd /data/fizhang-cx || exit 1
for j in 1 2 3; do
  f=quietrun_${j}_1.log
  echo "=== job $j ($f)"
  grep -E '^(run dir|cx_[a-z0-9]+ (built|up to date)|--- [a-z0-9_]+: rc|T [0-9]+ |check|stress|ABORT|CX_RUC|UALink)' "$f" |
    grep -vE '^--- .*: idle' | cut -c1-260
done
rd=$(grep -m 1 '^run dir' quietrun_3_1.log | awk '{print $3}' | tr -d ',')
echo "=== job 3 run dir $rd"
ls -la /data/fizhang-cx/${rd#/cx/} 2>&1 | tail -n 20
n=$(grep -oE 'ABORT: ly_[0-9]+_[A-Za-z0-9_]+' quietrun_3_1.log | head -n 1 | sed 's/ABORT: //')
echo "=== the stopped run: $n"
cat /data/fizhang-cx/${rd#/cx/}/$n.log 2>&1 | cut -c1-260 | tail -n 60
echo "===Q19SHOW_DONE $(date -Is)"
