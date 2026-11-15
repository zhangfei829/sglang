#!/bin/bash
# read-only: _cx_oldq.sh over the quietrun logs a later queue moved into quietrun_old/DIR. _cx_oldqd.sh DIR
cd /data/fizhang-cx || exit 1
QLOG="quietrun_old/${1:?dir}/quietrun_*.log" bash /data/fizhang-cx/_cx_oldq.sh
grep -hE 'foreign KFD|no foreign' quietrun_old/$1/quietrun_*.log
