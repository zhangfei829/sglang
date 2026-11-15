#!/bin/bash
# In fizhang-cx, no GPU use: the epilogue of kernel K (default: config 4 push) in assembly S (default the probe build's
# stage-2 bench): from the last WMMA on, every memory op, wait, barrier and TDM op in order, with its line number
set -uo pipefail
S=${S:-/cx/kts/b/cx_stage2.s}
K=${K:-_ZN2cx3g2pILi4ELi4ELi4ELi8ELi3ELx135331840EEEvNS_6G2ArgsE}
test -s "$S" || { echo "ABORT: $S missing"; exit 1; }
awk -v F="$K" 'index($0, F ":") == 1 { on = 1; next } on && /^\.Lfunc_end/ { exit } on { print NR": "$0 }' "$S" > /tmp/epi_body.txt
n=$(wc -l < /tmp/epi_body.txt)
[ "$n" -gt 100 ] || { echo "ABORT: kernel body has $n lines"; exit 1; }
lw=$(grep -n -E 'v_wmma' /tmp/epi_body.txt | tail -n 1 | cut -d: -f1)
echo "body $n lines, last WMMA at body line $lw"
tail -n +"$lw" /tmp/epi_body.txt | grep -E 'global_load|global_store|tensor_|s_wait_|s_barrier|ds_store|buffer_|s_cbranch|s_branch|^[0-9]+: \.LBB|s_memrealtime|s_sendmsg' | head -n "${N:-260}"
echo "===EPIASM_DONE"
