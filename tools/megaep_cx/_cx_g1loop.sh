#!/bin/bash
# The hot blocks of g1fourp in an ISA listing ($1, default kh/a/cx_layer.s): a line for each basic block with at
# least WANT (default 32) v_wmma; BLK=<label> also prints that block as its instruction sequence with runs of one
# mnemonic collapsed ("x n"), waits, barriers, branches and s_set_vgpr_msb with their operand
S=${1:-/data/fizhang-cx/kh/a/cx_layer.s}
test -s "$S" || { echo "ABORT: no $S"; exit 1; }
awk '/^_ZN[0-9a-z]*cx7g1fourp[^ ]*: / { on = 1 } on && /^\.Lfunc_end/ { on = 0 } on' "$S" > /tmp/g1p.s
n=$(wc -l < /tmp/g1p.s)
echo "g1fourp: $n lines"
[ "$n" -gt 1000 ] || { echo "ABORT: g1fourp not found or too short"; exit 1; }
awk -v want="${WANT:-32}" -v show="${BLK:-none}" '
  function put(p, c) { return (c > 1 ? p " x" c : p) "\n" }
  function flush() {
    if (prev != "") seq = seq put(prev, cnt)
    if (nw >= want) printf "=== block %s: %d v_wmma, %d ds_load, %d s_wait_dscnt, %d lines\n", blk, nw, nl, nd, ni
    if (blk == show) printf "%s", seq
    prev = ""; seq = ""; nw = 0; nl = 0; nd = 0; cnt = 0; ni = 0
  }
  /^\.LBB/ { flush(); blk = $1; sub(/:+$/, "", blk); next }
  /^[ \t]+[a-z_]/ {
    m = $1
    ni++
    if (m ~ /^s_wait/ || m ~ /^s_barrier/ || m ~ /^s_set_vgpr_msb/ || m ~ /^s_cbranch/ || m ~ /^s_branch/) m = m " " $2
    if (m ~ /^v_wmma/) nw++
    if (m ~ /^ds_load/) nl++
    if (m ~ /^s_wait_dscnt/) nd++
    if (m == prev) cnt++
    else { if (prev != "") seq = seq put(prev, cnt); prev = m; cnt = 1 }
    next
  }
  END { flush() }
' /tmp/g1p.s
echo "===G1LOOP_DONE"
