#!/bin/bash
# In fizhang-cx, read-only: where the gfx1250 TDM header and the cluster-launch API live, and what they say about
# multicast (workgroup mask) and cluster dimensions.
set -uo pipefail
H=$(find / -name amd_gfx1250_TDM.h -not -path '*/proc/*' 2>/dev/null | head -1)
echo "header: $H"
grep -n -i -E 'mask|multicast|cluster|workgroup' "$H" | head -40
D=$(dirname "$H")
echo "--- cluster API in hip headers"
grep -rn -E 'ClusterDim|cluster_dims|__cluster|hipLaunchKernelEx|ClusterDimension|cluster_id|clusterDim' "$D/.." 2>/dev/null | grep -v '^Binary' | head -30 | cut -c1-220
echo "--- clang builtins mentioning cluster"
B=$(dirname $(which hipcc))/../lib/llvm/lib/clang
grep -rhn -o -E '__builtin_amdgcn_[a-z_]*cluster[a-z_]*' "$B" 2>/dev/null | sort -u | head -20
echo ===DONE
