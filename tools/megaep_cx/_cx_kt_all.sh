#!/bin/bash
# _cx_ktrace.py again over every kernel-trace directory of one run, in the container: RUN=<mmdd_HHMMSS>
set -u
for d in /cx/runs/$RUN/pf_*/; do
  echo "--- $(basename $d)"
  python3 /cx/_cx_ktrace.py $d | grep -v '^agent .*GEMM2 [0-9]'
done
echo "===KTALL_DONE"
