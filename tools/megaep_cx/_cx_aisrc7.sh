#!/bin/bash
# C3-1 host, read-only: AITER main's GEMM2 return scatter (mxfp4_preshuffle_gfx1250_tdm.py around its
# tensor_store_gather call) and how the flat symmetric base / row index is formed. Ends with ===AISRC7_DONE.
G=/data/fizhang-cx/aiter_main/aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py
echo "=== $G 2420-2530"
sed -n '2420,2530p' $G
echo "===AISRC7_DONE $(date -Is)"
