#!/bin/bash
# In fizhang-cx: opcode histogram of the epilogue (everything after the last WMMA) of the named kernels in
# /cx/k/cx_gemm1.s (run _cx_isa.sh first; no GPU use).  usage: _cx_epi.sh <mangled kernel name> ...
set -uo pipefail
S=/cx/k/cx_gemm1.s
test -s $S || { echo "ABORT: $S missing"; exit 1; }
for F in "$@"; do
  echo "=== $F"
  awk -v F="$F" '
    $0 ~ "^" F ":" { on = 1; next }
    on && $0 ~ "^.Lfunc_end" { on = 0 }
    !on { next }
    /^[.A-Za-z_0-9]+:/ { next }
    {
      op = $1
      if (op == "" || op ~ /^[.;\/]/) next
      ins[++n] = op
      if (op ~ /^v_wmma/) lw = n
    }
    END {
      if (n < 100) { print "ABORT: kernel body has " n " instructions"; exit 1 }
      for (i = lw + 1; i <= n; i++) { h[ins[i]]++; t++ }
      printf "instructions %d, last WMMA at %d, after it %d\n", n, lw, t
      for (o in h) printf "%6d %s\n", h[o], o | "sort -rn"
    }' $S
done
echo ===DONE
