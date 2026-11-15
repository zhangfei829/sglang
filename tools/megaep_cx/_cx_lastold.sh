#!/bin/bash
# read-only: the runs of the queue whose quietrun logs the next queue moved into quietrun_old/DIR (default the newest
# DIR): the foreign-KFD verdicts, then _cx_ainnres.sh over the runs. _cx_lastold.sh [DIR]
cd /data/fizhang-cx || exit 1
d=${1:-$(ls -t quietrun_old | head -n 1)}
echo "old dir $d"
ids=$(grep -h -o 'run dir /cx/runs/[0-9_]*' quietrun_old/$d/quietrun_*.log | sed -e 's|.*/||' | sort -u)
grep -hE 'foreign KFD|no foreign|void' quietrun_old/$d/quietrun_*.log
bash /data/fizhang-cx/_cx_ainnres.sh $ids
