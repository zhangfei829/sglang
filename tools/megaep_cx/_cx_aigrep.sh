#!/bin/bash
# Read-only look at the AITER tree (in fizhang-cx): where the Mega MoE stage-2 (GEMM2 + scatter) kernel lives and how
# it stores. AIDIR: the tree (default /cx/aiter_main; /app/aiter is the image's own install)
ls -d /cx/aiter_main /app/aiter /cx/aiter* 2>&1
cd "${AIDIR:-/cx/aiter_main}" || exit 1
git log -1 --format='%h %ci'
echo "=== files naming stage2_fused"
grep -rl --include=*.py -e 'stage2_fused' . 2>/dev/null
echo "=== files naming a scatter in a mega / ep moe kernel"
grep -rl --include=*.py -e 'scatter' . 2>/dev/null | grep -i -e mega -e 'ep_' -e moe
echo "=== tdm store / tensor_store mentions"
grep -rn --include=*.py -e 'tensor_store' -e 'tdm_store' -e 'store_tdm' -e 'tensor_save' . 2>/dev/null | grep -i -e mega -e moe -e tdm
echo "===AIGREP_DONE"
