#!/bin/bash
# In fizhang-cx: the standalone GEMM1 point (G1GT tokens, default 16384; CX_G1REPS timed reps) on GPUs 0-3 at once,
# one process a GPU; prints each process's timing lines tagged with its GPU
cd /cx/k || exit 1
T=${G1GT:-16384}
for g in 0 1 2 3; do
  HIP_VISIBLE_DEVICES=$g timeout -s KILL 300 ./cx_gemm1 $T 77 0 7 > /tmp/g1par_$g.log 2>&1 &
done
wait
for g in 0 1 2 3; do
  grep -E '^T [0-9]+ w8|^reps |^check:|^stress:' /tmp/g1par_$g.log | sed "s/^/g1par GPU $g: /"
done
echo "===G1PAR_DONE"
