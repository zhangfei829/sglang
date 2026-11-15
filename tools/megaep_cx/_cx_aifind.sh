#!/bin/bash
# read-only: where AITER's mega MoE calls the fused GEMM2 (enable_ep_scatter on) and the tuning rows it uses
A=${AIDIR:-/app/aiter}
grep -n -r -E 'enable_ep_scatter' $A/aiter --include=*.py | grep -v -E 'const_expr|if enable|raise|^.*#' | head -n 30
echo "--- tuning tables naming tile_m2"
grep -l -r -E 'tile_m2' $A/aiter --include=*.csv --include=*.json --include=*.py 2>/dev/null | head -n 20
for f in $(grep -l -r -E 'tile_m2' $A/aiter --include=*.csv --include=*.json 2>/dev/null | head -n 4); do
  echo "=== $f"
  head -n 3 $f
  grep -E '7168' $f | grep -E '3072' | head -n 20
done
echo "--- recipe.py tile / buffer / cta lines"
grep -n -E 'tile_m2|tile_n2|tile_k2|num_buffers|ctas|next_stage|prefetch|persistent|cluster' $A/aiter/ops/flydsl/kernels/mega_moe_gfx1250/recipe.py | head -n 60
echo "===AIFIND_DONE"
