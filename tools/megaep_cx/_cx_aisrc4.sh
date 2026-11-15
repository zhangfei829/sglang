#!/bin/bash
# C-rack host, read only (no GPU): the image AITER's gfx1250 GEMM2 scatter epilogue, its layout notes, its TDM
# descriptor bits and the scatter itself.
cd /tmp || exit 1
C=fizhang-cx
F=/app/aiter/aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py
echo "--- 100-130"
docker exec $C sed -n '100,130p' $F
echo "--- 420-450"
docker exec $C sed -n '420,450p' $F
echo "--- 920-950"
docker exec $C sed -n '920,950p' $F
echo "--- 2420-2560"
docker exec $C sed -n '2420,2560p' $F
echo "===AISRC4_DONE $(date -Is)"
