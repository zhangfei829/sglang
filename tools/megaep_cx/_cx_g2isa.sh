#!/bin/bash
# In fizhang-cx, no GPU use: device assembly of SRC (default /cx/cx_gemm2.hip) -> KD/cx_gemm2.s (default /cx/k), then
# for each named kernel (default: the main kernel and the 512x32 tail) the per-block instruction mix of its large
# blocks and the opcode histogram after its last WMMA (the epilogue).
set -uo pipefail
SRC=${SRC:-/cx/cx_gemm2.hip}
KD=${KD:-/cx/k}
mkdir -p "$KD" && cd "$KD" || exit 1
cp "$SRC" cx_gemm2_isa.hip && sed -i 's/\x0d//' cx_gemm2_isa.hip
md5sum cx_gemm2_isa.hip
hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o cx_gemm2.s cx_gemm2_isa.hip 2>&1 | grep -E 'error' | head -20
S=$KD/cx_gemm2.s
test -s $S || { echo "ABORT: $S missing"; exit 1; }
[ $# -gt 0 ] || set -- _ZN2cx3g2kILi8ELi4ELi4ELi8ELi4ELx0EEEvNS_6G2ArgsE _ZN2cx3g2kILi8ELi8ELi4ELi2ELi4ELx0EEEvNS_6G2ArgsE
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
      ins[++ni] = op
      if (op ~ /^v_wmma/) lw = ni
      n[blk]++; tot++
      if (op ~ /^v_wmma/) w[blk]++
      else if (op ~ /^ds_load/) dl[blk]++
      else if (op ~ /^ds_store/) dst[blk]++
      else if (op ~ /^global_load_async/) ga[blk]++
      else if (op ~ /^global_store/) gs[blk]++
      else if (op == "s_wait_dscnt") wd[blk]++
      else if (op ~ /^s_barrier/) bar[blk]++
      else if (op ~ /^v_/) va[blk]++
      else if (op ~ /^s_/) sa[blk]++
      else oth[blk]++
      if (op ~ /^s_cbranch|^s_branch/) br[blk] = op " " $2
    }
    END {
      if (ni < 100) { print "ABORT: kernel body has " ni " instructions"; exit 1 }
      printf "total instructions %d\n", tot
      printf "%-14s %5s %5s %5s %5s %5s %5s %4s %4s %5s %5s  %s\n", "block", "inst", "wmma", "dsld", "dsst", "gasyn", "gst", "wds", "bar", "valu", "salu", "branch"
      for (i = 1; i <= nb; i++) {
        b = order[i]
        if (n[b] < 40) continue
        printf "%-14s %5d %5d %5d %5d %5d %5d %4d %4d %5d %5d  %s\n", b, n[b], w[b], dl[b], dst[b], ga[b], gs[b], wd[b], bar[b], va[b], sa[b], br[b]
      }
      t = 0
      for (i = lw + 1; i <= ni; i++) { h[ins[i]]++; t++ }
      printf "after the last WMMA (at %d): %d instructions\n", lw, t
      for (o in h) printf "%6d %s\n", h[o], o | "sort -rn | head -25"
    }' $S
done
echo ===DONE
