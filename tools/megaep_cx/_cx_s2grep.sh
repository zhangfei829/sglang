#!/bin/bash
# C3-1 host, read-only: the stage-2 summary lines (stage2 | GEMM2+send | GEMM2 local y | combine) of every run at T=$1
T=${1:-1024}
grep -H -E "^T $T pol [0-9]+: stage2" /data/fizhang-cx/runs/*/*.log 2>/dev/null | tail -n 12
echo "===DONE"
