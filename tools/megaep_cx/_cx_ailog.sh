#!/bin/bash
# In fizhang-cx: the tables of one AITER bench log, without the JIT / config / warning chatter. _cx_ailog.sh LOG
L=${1:?log}
grep -vE '^\[aiter\]|^W[0-9]{4} |NUMA balancing|^\{"name"|_warn_once|UserWarning' "$L" | grep -vE '^\s*$' | cut -c1-220
echo "===AILOG_END"
