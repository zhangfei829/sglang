#!/bin/bash
# read-only: every cell of a layer run, one line each (arm from the file name), sorted by T, arm, round; then the
# count of cells per arm whose log has the arm's own printf (ARMGREP, default CX_DTDM:) and the check lines' verdicts.
# _cx_lyres.sh RUNID
cd /data/fizhang-cx/runs/${1:?run id} || exit 1
for f in $(ls ly_*_r*.log | sort -t_ -k2,2n -k3); do
  l=$(grep -h -E '^T [0-9]+ layer' "$f" | head -n 1 | sed -e 's/ (dedup.*//' -e 's/^T [0-9]* layer //')
  echo "${f%.log}: ${l:-NO LAYER LINE}"
done
g=${ARMGREP:-CX_DTDM:}
echo "--- cells with '$g': $(grep -l -F "$g" ly_*.log | wc -l) of $(ls ly_*.log | wc -l)"
grep -l -F "$g" ly_*.log | sed -e 's/_r[0-9]*\.log$//' | sort | uniq -c
echo "--- check verdicts (count of cells)"
grep -h -E '^dispatch check|^check:|^GEMM1 check|^stress' ly_*.log | sed -e 's/ (max err.*//' | sort | uniq -c
echo "--- ABORT / FAIL lines"
grep -h -E 'ABORT|FAIL' ly_*.log | sort | uniq -c
echo "===LYRES_DONE"
