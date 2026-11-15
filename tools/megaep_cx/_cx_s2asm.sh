#!/bin/bash
# In fizhang-cx, no GPU use: compile /cx/kc2/cx_stage2.hip (copied by _cx_s2cc.sh) to assembly and print, for the
# kernels matching PAT, every cache-control / fence / atomic / wait instruction with its instruction number, and how
# many async loads and tensor stores each kernel has by scope
set -uo pipefail
PAT=${PAT:-(g2pILi4ELi4ELi4ELi8ELi3ELx1209008128E|3fwdILi16ELi5ELi2E)}
cd /cx/kc2 || exit 1
test -s cx_stage2.hip || { echo "ABORT: run _cx_s2cc.sh first"; exit 1; }
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -S --cuda-device-only -o cx_stage2.s cx_stage2.hip > asm.log 2>&1
echo "asm rc $?"
test -s cx_stage2.s || { head -n 20 asm.log; echo "ABORT: no asm"; exit 1; }
awk -v P="$PAT" '
  function flush() { if (nm != "" && on) printf "   async loads: %d dev-scope, %d other; tensor stores: %d dev-scope, %d other\n", ald, alo, tsd, tso }
  /^_Z[A-Za-z0-9_]*:/ { flush(); nm = $1; sub(/:$/, "", nm); on = (nm ~ P); ni = 0; ald = alo = tsd = tso = 0; if (on) print "=== " nm; next }
  on && /^.Lfunc_end/ { flush(); on = 0; nm = "" }
  !on { next }
  { op = $1; if (op == "" || op ~ /^[.;\/]/ || op ~ /:$/) next; ni++ }
  /global_load_async_to_lds/ { if ($0 ~ /SCOPE_DEV/) ald++; else alo++; next }
  /tensor_store_from_lds/ { if ($0 ~ /SCOPE_DEV/) tsd++; else tso++; next }
  /global_wb|global_inv|buffer_|atomic|_inv|_wb|s_sleep|s_wait_asynccnt|s_wait_tensorcnt|global_load_b32|global_store_b32/ {
    line = $0; sub(/^[ \t]+/, "", line); sub(/[ \t]*;.*$/, "", line); printf "%6d %s\n", ni, line }
' cx_stage2.s | head -n 200
echo "===S2ASM_DONE"
