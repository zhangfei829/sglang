#!/bin/bash
# Host, read-only: CK's documented semantics of CLUSTER_LOAD_ASYNC_TO_LDS (participation mask, timeout, completion).
set -uo pipefail
F=/data/fizhang-cx/aiter_main/3rdparty/composable_kernel/include/ck_tile/core/arch/amd_cluster_load.hpp
grep -n -E '^//|^ *//|\* ' "$F" | head -90 | cut -c1-200
echo ===DONE
