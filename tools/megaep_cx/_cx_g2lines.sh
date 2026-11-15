#!/bin/bash
# In fizhang-cx, no GPU use: instructions A .. B (counted as in _cx_g2spill.sh) of kernel F in /cx/kc/cx_gemm2.s
# (run _cx_g2spill.sh first), with their block labels.
set -uo pipefail
F=${F:-_ZN2cx3g2pILi4ELi4ELi4ELi8ELi3ELx135266304EEEvNS_6G2ArgsE}
A=${A:-1562}
B=${B:-1830}
S=/cx/kc/cx_gemm2.s
test -s $S || { echo "ABORT: $S missing"; exit 1; }
awk -v F="$F" -v A="$A" -v B="$B" '
  $0 ~ "^" F ":" { on = 1; next }
  on && $0 ~ "^.Lfunc_end" { on = 0 }
  !on { next }
  /^[.A-Za-z_0-9]+:/ { if (ni >= A && ni <= B) print $1; next }
  {
    op = $1
    if (op == "" || op ~ /^[.;\/]/) next
    ni++
    if (ni >= A && ni <= B) { sub(/^[ \t]+/, ""); sub(/[ \t]*;.*$/, ""); printf "%5d %s\n", ni, $0 }
  }' $S
echo "===LINES_DONE"
