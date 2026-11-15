#!/bin/bash
# C-rack host, read only (no GPU): where the image's AITER (/app/aiter) builds its gfx1250 Mega stage 2 and combine,
# to read how it returns the expert outputs (one row a pick, or summed a (token, rank) first).
cd /tmp || exit 1
C=fizhang-cx
docker exec $C bash -c 'cd /app/aiter && grep -rlE "ep_combine_fused|stage2_fused|MegaMoEGfx1250" --include=*.py --include=*.hip --include=*.cpp --include=*.h . 2>/dev/null | head -n 30'
echo ---
docker exec $C bash -c 'cd /app/aiter && grep -rnE "def (stage2|combine|_combine|_stage2)|ep_combine_fused|reduce.*(token|rank)|per_?(token|rank).*sum" --include=*.py aiter/ops/flydsl aiter/mega* aiter/fused_moe* 2>/dev/null | head -n 60'
echo "===AISRC_DONE $(date -Is)"
