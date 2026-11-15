#!/bin/bash
# Per-GPU GEMM1 span, GEMM2 and combine+wait (us) of every layer trace (lp_*.kt, _cx_lytrace.py) in run dir $1.
# rocprofv3 numbers the agents CPUs first: agent 2 is GPU 0.
cd "$1" || exit 1
for f in lp_*.kt; do
  sed -nE 's/^agent Agent ([0-9]+): .*GEMM1 span ([0-9.]+) .*GEMM2 ([0-9.]+) .*combine\+wait ([0-9.]+) .*/\1 \2 \3 \4/p' "$f" |
    awk -v f="${f%.kt}" '{ a = a sprintf("  GPU%d %s/%s/%s", $1 - 2, $2, $3, $4) } END { print f ": GEMM1/GEMM2/combine+wait" a }'
done
echo "===KTAG_DONE"
