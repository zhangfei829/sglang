#!/bin/bash
# C3-1 host, read-only: in AITER main (/data/fizhang-cx/aiter_main), how the gfx1250 Mega MoE kernels fill the TDM
# store descriptor for the GEMM2 return scatter: temporal hint / scope / early timeout bits, and where they come from.
# Ends with ===AISRC5_DONE.
A=/data/fizhang-cx/aiter_main
D=$A/aiter/ops/flydsl/kernels/mega_moe_gfx1250
echo "AITER $(git -C $A log -1 --format='%h %ci')"
ls $D $D/stages 2>&1 | head -n 40
echo "=== files that build TDM descriptors"
grep -rlE 'early_timeout|tensor_store|store_gather|scope_trait|temporal|th=|\bnt=' $D 2>/dev/null | head -n 20
echo "=== early_timeout / th / scope / nt in the descriptors"
grep -rnE 'early_timeout|scope_trait|temporal_hint|\bth\b *=|\bth=|\bnt\b *=|\bnt=|cache_policy|cpol|sc0|sc1' $D 2>/dev/null |
  cut -c1-220 | head -n 60
echo "=== the TDM descriptor helper (where bits are packed)"
f=$(grep -rlE 'def .*tdm.*desc|def make_tdm|tensor_store_gather' $A/aiter/ops/flydsl 2>/dev/null | head -n 3)
echo "$f"
for x in $f; do grep -nE 'early|timeout|th|scope|nt|<< *2[0-9]|bit' "$x" | cut -c1-200 | head -n 40; done
echo "===AISRC5_DONE $(date -Is)"
