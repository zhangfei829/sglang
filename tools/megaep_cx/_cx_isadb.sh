#!/bin/bash
# The TDM waits and stores of the kst GEMM2 kernels (stores sent during the next unit) next to the default TDM-y push
# ones (run after _cx_isaflat.sh, in the container; reads /cx/isaflat/new only).
W=/cx/isaflat/new/cx_stage2.fn
for n in 4ELi4ELx269549568E 4ELi4ELx1114112E 2ELi6ELx269549568E 2ELi6ELx1114112E; do
  f=$W/_ZN2cx3g2pILi8ELi4ELi4ELi${n}EEvNS_6G2ArgsE
  [ -s "$f" ] || { echo "ABORT: no $f"; exit 1; }
  echo "== $n: $(wc -l < "$f") lines"
  grep -c 'tensor_store' "$f" | sed 's/^/tensor stores: /'
  grep -E 's_wait_tensorcnt' "$f" | sort | uniq -c
done
echo "===ISADB_DONE $(date -Is)"
