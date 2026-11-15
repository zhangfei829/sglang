#!/bin/bash
# No GPU use: in assembly file $1, kernel $2, basic block $3 (label without the colon): its LDS reads, WMMAs and
# s_wait_* lines with their operands, in order, numbered (at most NMAX, default 80)
set -uo pipefail
S=$1
K=$2
L=$3
test -s "$S" || { echo "ABORT: $S missing"; exit 1; }
awk -v n="$K" -v l="$L" '
  index($0, n ":") == 1 { p = 1; next }
  p && /^\.Lfunc_end/ { exit }
  p && index($0, l ":") == 1 { b = 1; next }
  b && /^\.LBB[0-9_]+:/ { exit }
  b { sub(/[[:space:]]*;.*$/, ""); if ($1 ~ /^(ds_load|v_wmma|s_wait_|s_barrier)/) print ++c, $0 }' "$S" | head -n "${NMAX:-80}"
echo "===ISABLK_DONE"
