#!/bin/bash
# read-only, in fizhang-cx: one kernel's body from an assembly file, with line numbers; the realtime-clock reads and
# the waits / barriers / fences marked. _cx_fnasm.sh FILE SYMBOL [OUT]
f=${1:?asm} s=${2:?symbol} o=${3:-/tmp/fnasm.s}
awk -v s="$s:" '$1 == s {on = 1} on {print} on && /^\.Lfunc_end/ {exit}' "$f" > "$o"
echo "$s: $(wc -l < "$o") lines -> $o"
[ "$(wc -l < "$o")" -gt 20 ] || { echo "ABORT: body too short"; exit 1; }
grep -n -E 'REALTIME|s_getreg|s_memrealtime|s_sendmsg_rtn' "$o"
echo "--- waits, barriers, fences, global stores and atomics"
grep -n -E 's_wait_(storecnt|loadcnt|kmcnt|dscnt|xcnt)|s_barrier|global_inv|global_wb|buffer_inv|global_store|global_atomic|flat_store|s_sleep' "$o" | head -n 200
echo "===FNASM_DONE"
