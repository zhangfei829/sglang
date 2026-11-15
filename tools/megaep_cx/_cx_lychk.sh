#!/bin/bash
# the correctness lines of every layer log in the run dirs given (or the newest): prints the logs where a check or the
# stress comparison did not pass, then a count; ends with ===LYCHK_DONE
dirs=${*:-$(ls -d /data/fizhang-cx/runs/*/ | sort | tail -n 1)}
n=0
bad=0
for d in $dirs; do
  for f in "$d"/ly_*.log; do
    [ -f "$f" ] || continue
    n=$((n + 1))
    ok=1
    grep -q '^GPU plan check: 0 mismatches' "$f" || ok=0
    grep -qE '^dispatch check: ([0-9]+)/\1 sampled picks exact' "$f" || ok=0
    grep -qE '^GEMM1 check: scales ([0-9]+)/\1, codes ([0-9]+)/\2' "$f" || ok=0
    grep -qE '^check: 0 non-finite outputs; ([0-9]+)/\1 sampled values within' "$f" || ok=0
    grep -q '^stress: 3 runs, 0 with differences' "$f" || ok=0
    if [ "$ok" = 0 ]; then
      bad=$((bad + 1))
      echo "NOT PASSED: $f"
      grep -E '^(GPU plan check|dispatch check|GEMM1 check|check:|stress:)' "$f"
    fi
  done
done
echo "$n layer logs, $bad not passed"
echo "===LYCHK_DONE"
