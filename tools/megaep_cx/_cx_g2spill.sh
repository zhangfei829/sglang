#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of SRC (default /cx/cx_gemm2.hip) in /cx/kc; for kernel F (mangled
# name) the blocks that hold scratch (spill) instructions: label, instructions, WMMAs, scratch stores / loads, and
# whether the block lies before the last WMMA of the kernel (main loop) or after it (epilogue).
set -uo pipefail
SRC=${SRC:-/cx/cx_gemm2.hip}
F=${F:-_ZN2cx3g2pILi4ELi4ELi4ELi8ELi3ELx135266304EEEvNS_6G2ArgsE}
mkdir -p /cx/kc && cd /cx/kc || exit 1
cp "$SRC" cx_gemm2_s.hip && sed -i 's/\x0d//' cx_gemm2_s.hip || exit 1
md5sum cx_gemm2_s.hip | cut -c1-8
hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o cx_gemm2.s cx_gemm2_s.hip 2>&1 | grep -E 'error' | head -n 20
test -s cx_gemm2.s || { echo "ABORT: no assembly"; exit 1; }
awk -v F="$F" '
  $0 ~ "^" F ":" { on = 1; blk = "entry"; order[++nb] = blk; next }
  on && $0 ~ "^.Lfunc_end" { on = 0 }
  !on { next }
  /^[.A-Za-z_0-9]+:/ { blk = $1; order[++nb] = blk; next }
  {
    op = $1
    if (op == "" || op ~ /^[.;\/]/) next
    ni++; n[blk]++
    if (op ~ /^v_wmma/) { w[blk]++; lw = ni; lwb = blk }
    if (op ~ /scratch|buffer|private|flat_/) { other[op]++; if (++ns <= 60) at[ns] = ni " " blk " " op }
    if (op ~ /^scratch_store|^buffer_store/) ss[blk]++
    if (op ~ /^scratch_load|^buffer_load/) sl[blk]++
    if (!(blk in first)) first[blk] = ni
    if (op ~ /^s_cbranch|^s_branch/) br[blk] = op " " $2
  }
  END {
    if (ni < 100) { print "ABORT: kernel body has " ni " instructions"; exit 1 }
    printf "kernel %d instructions, last WMMA at %d (block %s)\n", ni, lw, lwb
    for (o in other) printf "  op %-28s %d\n", o, other[o]
    for (i = 1; i <= ns && i <= 60; i++) print "  at " at[i]
    for (i = 1; i <= nb; i++) {
      b = order[i]
      printf "  block %-14s from %5d inst %5d wmma %3d scratch %2d/%2d  %s\n", b, first[b], n[b], w[b], ss[b], sl[b], br[b]
    }
    for (i = 1; i <= nb; i++) {
      b = order[i]
      if (ss[b] + sl[b] == 0) continue
      printf "%-14s inst %5d wmma %4d scratch st %3d ld %3d  %s\n", b, n[b], w[b], ss[b], sl[b], first[b] > lw ? "after the last WMMA" : "at or before the last WMMA"
    }
  }' cx_gemm2.s
echo "===SPILL_DONE"
