#!/bin/bash
# In fizhang-cx, no GPU use: assemble /cx/kc2/cx_stage2.hip (copied by _cx_s2cc.sh) and, for the kernels matching
# PAT (default the forwarder fwd<16,5,2,512>) and cx_p2p's push kernel (/cx/kl/cx_p2p.hip), print every wait,
# TDM store, async load, LDS access and barrier with its instruction number, so the waits ahead of each TDM store
# can be compared
set -uo pipefail
PAT=${PAT:-_Z3fwdILi16ELi5ELi2ELi512EEv7FwdArgs}
PPAT=${PPAT:-push}
N=${N:-260}
show() {  # $1 asm, $2 kernel name pattern
  awk -v P="$2" '
    /^_Z[A-Za-z0-9_]*:/ { nm = $1; sub(/:$/, "", nm); on = (nm ~ P); ni = 0; if (on) print "=== " nm; next }
    on && /^.Lfunc_end/ { on = 0; printf "   (%d instructions)\n", ni }
    !on { next }
    { op = $1; if (op == "" || op ~ /^[.;\/]/) next; if (op ~ /:$/) { print "       " op; next }; ni++ }
    /s_wait_|tensor_store|tensor_load|global_load_async|s_barrier|s_sleep|ds_load|ds_store|s_cbranch|s_branch/ {
      line = $0; sub(/^[ \t]+/, "", line); sub(/[ \t]*;.*$/, "", line); printf "%6d %s\n", ni, line }
  ' "$1"
}
mkdir -p /cx/kc2 && cd /cx/kc2 || exit 1
cp /cx/cx_stage2.hip /cx/cx_gemm2.hip . && sed -i 's/\x0d//' cx_stage2.hip cx_gemm2.hip || exit 1
md5sum cx_stage2.hip cx_gemm2.hip
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -S --cuda-device-only -o cx_stage2.s cx_stage2.hip > asm.log 2>&1
echo "stage2 asm rc $?"
test -s cx_stage2.s || { head -n 20 asm.log; echo "ABORT: no asm"; exit 1; }
show cx_stage2.s "$PAT" | head -n "$N"
cd /cx/kl || exit 1
cp /cx/cx_p2p.hip . && sed -i 's/\x0d//' cx_p2p.hip || exit 1
md5sum cx_p2p.hip
hipcc -O3 -std=c++17 --offload-arch=gfx1250 -S --cuda-device-only -o cx_p2p.s cx_p2p.hip > asm.log 2>&1
echo "p2p asm rc $?"
test -s cx_p2p.s || { head -n 20 asm.log; echo "ABORT: no asm"; exit 1; }
grep -o '^_Z[A-Za-z0-9_]*:' cx_p2p.s
show cx_p2p.s "$PPAT" | head -n "$N"
echo "===FWDASM_DONE"
