#!/bin/bash
# No GPU use. LIST=1: every kernel in assembly file $1 whose name contains $2, with its body length. Else, for the one
# kernel named $2: its instruction counts by mnemonic (top NTOP, default 30), then each basic block with at least MINW
# (default 8) WMMAs as a sequence of short codes:
#   M = WMMA, r / w = LDS read / write, A = async global-to-LDS load, T = tensor (TDM) op, g / G = global load / store,
#   Bs / Bw / B = barrier signal / wait / other, dsN / asyncN / tensorN / loadN / load_dsN ... = s_wait_<counter>cnt with
#   immediate N (as printed)
set -uo pipefail
S=$1
K=$2
test -s "$S" || { echo "ABORT: $S missing"; exit 1; }
if [ "${LIST:-0}" = 1 ]; then
  grep -oE '^_Z[A-Za-z0-9_]+:' "$S" | tr -d ':' | grep -F "$K" | sort -u | while read -r n; do
    l=$(awk -v n="$n" 'index($0, n ":") == 1 { p = 1; next } p && /^\.Lfunc_end/ { exit } p { c++ } END { print c + 0 }' "$S")
    echo "$l $n"
  done
  echo "===ISASEQ_DONE"
  exit 0
fi
B=/tmp/isaseq_$$.s
awk -v n="$K" 'index($0, n ":") == 1 { p = 1; next } p && /^\.Lfunc_end/ { exit } p { print }' "$S" |
  sed -E 's/[[:space:]]*;.*$//; /^[[:space:]]*$/d' > "$B"
nl=$(wc -l < "$B")
[ "$nl" -gt 50 ] || { echo "ABORT: body of $K is $nl lines"; rm -f "$B"; exit 1; }
echo "body $nl lines"
awk '$1 !~ /^\./ && $1 !~ /:$/ { c[$1]++ } END { for (m in c) printf "%6d %s\n", c[m], m }' "$B" | sort -rn | head -n "${NTOP:-30}"
awk -v minw="${MINW:-8}" '
  function flush() {
    if (nw >= minw) printf "block %s: %d WMMAs, %d instructions\n%s\n", lab, nw, ni, seq
    seq = ""; nw = 0; ni = 0
  }
  /:$/ { flush(); lab = $1; next }
  $1 ~ /^\./ { next }
  {
    m = $1; ni++; code = ""
    if (m ~ /^v_wmma/) { code = "M"; nw++ }
    else if (m ~ /^ds_load/ || m ~ /^ds_read/) code = "r"
    else if (m ~ /^ds_store/ || m ~ /^ds_write/) code = "w"
    else if (m ~ /async/ && m ~ /load/) code = "A"
    else if (m ~ /^tensor_/) code = "T"
    else if (m ~ /^global_load/ || m ~ /^buffer_load/) code = "g"
    else if (m ~ /^global_store/ || m ~ /^buffer_store/) code = "G"
    else if (m == "s_barrier_signal") code = "Bs"
    else if (m == "s_barrier_wait") code = "Bw"
    else if (m ~ /^s_barrier/) code = "B"
    else if (m ~ /^s_wait_/) { v = $2; sub(/^0x/, "", v); t = substr(m, 8); gsub(/cnt/, "", t); code = t v }
    if (code != "") seq = seq code " "
  }
  END { flush() }' "$B"
rm -f "$B"
echo "===ISASEQ_DONE"
