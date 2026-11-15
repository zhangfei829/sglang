#!/bin/bash
# Read-only: AITER's GEMM2 + scatter epilogue, its TDM gather-store shim and the stage-2 recipe (in fizhang-cx)
A=${AIDIR:-/app/aiter}/aiter/ops/flydsl/kernels
K=$A/mxfp4_preshuffle_gfx1250_tdm.py
wc -l $K $A/mega_moe_gfx1250/tdm_gather_shim.py $A/mega_moe_gfx1250/recipe.py
echo "=== keywords in the GEMM2 kernel"
grep -n -e 'cache_policy' -e 'scatter' -e 'persistent' -e 'prefetch' -e 'num_buffers' -e 'waves_per_eu' -e 'tile_m' -e 'tile_n' -e 'def ' -e 's_wait_tensorcnt' -e 'tensorcnt' -e 'remote' -e 'peer' $K
echo "=== epilogue ${LO:-2440}..${HI:-2540}"
sed -n "${LO:-2440},${HI:-2540}p" $K
echo "=== tensor_store_gather"
sed -n '270,300p' $A/mega_moe_gfx1250/tdm_gather_shim.py
echo "=== recipe: stage 2"
grep -n -i -e 'stage2' -e 'tile' -e 'K3072' -e '16384' -e 'cluster' -e 'mcast' $A/mega_moe_gfx1250/recipe.py
echo "===AIREAD_DONE"
