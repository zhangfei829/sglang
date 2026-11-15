#!/bin/bash
# In fizhang-cx: per basic block instruction mix of the named kernels in /cx/k/cx_gemm1.s (no GPU use).
# usage: _cx_isastat.sh <mangled kernel name> ...
set -uo pipefail
S=/cx/k/cx_gemm1.s
test -s $S || { echo "ABORT: $S missing"; exit 1; }
for F in "$@"; do
  echo "=== $F"
  awk -v F="$F" '
    $0 ~ "^" F ":" { on = 1; blk = "entry"; order[++nb] = blk; next }
    on && $0 ~ "^.Lfunc_end" { on = 0 }
    !on { next }
    /^[.A-Za-z_0-9]+:/ { blk = $1; order[++nb] = blk; next }
    {
      op = $1
      if (op == "" || op ~ /^[.;\/]/) next
      n[blk]++; tot++
      if (op ~ /^v_wmma/) w[blk]++
      else if (op ~ /^ds_load/) dl[blk]++
      else if (op ~ /^ds_/) dso[blk]++
      else if (op == "s_set_vgpr_msb") msb[blk]++
      else if (op == "s_wait_dscnt") wd[blk]++
      else if (op == "s_wait_tensorcnt") wt[blk]++
      else if (op ~ /^tensor_load/) tl[blk]++
      else if (op ~ /^s_barrier/) bar[blk]++
      else if (op == "s_nop") nop[blk]++
      else if (op ~ /^v_/) va[blk]++
      else if (op ~ /^s_/) sa[blk]++
      else oth[blk]++
      if (op ~ /^s_cbranch|^s_branch/) br[blk] = op " " $2
    }
    END {
      printf "total instructions %d\n", tot
      printf "%-14s %5s %5s %5s %4s %4s %4s %4s %4s %4s %5s %5s %4s  %s\n", "block", "inst", "wmma", "dsld", "dsx", "msb", "wds", "wtc", "tdm", "bar", "valu", "salu", "nop", "branch"
      for (i = 1; i <= nb; i++) {
        b = order[i]
        if (n[b] < 40) continue
        printf "%-14s %5d %5d %5d %4d %4d %4d %4d %4d %4d %5d %5d %4d  %s\n", b, n[b], w[b], dl[b], dso[b], msb[b], wd[b], wt[b], tl[b], bar[b], va[b], sa[b], nop[b], br[b]
      }
    }' $S
done
echo ===DONE
