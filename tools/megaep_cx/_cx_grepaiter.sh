#!/bin/bash
# Host, read-only: facts from AITER source (read only, nothing copied): TDM in-flight limit, multicast builtins, IGLP knobs.
set -uo pipefail
A=/data/fizhang-cx/aiter_main
F=$(find $A -name s1f_stage1.py 2>/dev/null | head -1)
echo "s1f: $F"
[ -n "$F" ] && sed -n '140,160p' "$F"
echo "--- in-flight / outstanding mentions"
grep -rn -i -E 'in.?flight|outstanding|at most [0-9]+ tdm|max_tdm|tdm_depth' $A/aiter/ops/flydsl 2>/dev/null | head -12 | cut -c1-200
echo "--- cluster load async builtin names"
grep -rhn -o -E 'cluster_load_async_to_lds[a-z0-9_]*|cluster_workgroup[a-z_]*|s_cluster_barrier|amdgpu-cluster-dims' $A 2>/dev/null | sort | uniq -c | head -12
G=$(find $A -name mxfp4_preshuffle_gfx1250_tdm.py 2>/dev/null | head -1)
echo "gemm: $G"
[ -n "$G" ] && grep -n -E 'cluster_load_async|wg_mask|mcast|multicast' "$G" | head -20 | cut -c1-200
echo ===DONE
