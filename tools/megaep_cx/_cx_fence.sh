#!/bin/bash
# container, compile only (no GPU): the memory-model instructions of /cx/cx_fence.hip's kernels on gfx1250
set -u
cd /tmp
hipcc --offload-arch=gfx1250 -O3 -S --cuda-device-only /cx/cx_fence.hip -o /tmp/cx_fence.s 2>&1 | tail -n 5
test -s /tmp/cx_fence.s || { echo "ABORT: no asm"; exit 1; }
awk '/^[a-z_]+:/ {fn=$1} /global_wb|global_inv|buffer_|s_wait|global_atomic|global_load|global_store|s_sleep|s_barrier|scope:/ {if (fn != "") print fn, $0}' /tmp/cx_fence.s
echo "===DONE"
