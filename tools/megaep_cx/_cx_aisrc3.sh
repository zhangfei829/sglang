#!/bin/bash
# C-rack host, read only (no GPU): how the image AITER's gfx1250 GEMM2 scatter epilogue writes the peer slots.
cd /tmp || exit 1
C=fizhang-cx
docker exec $C bash -c 'cd /app/aiter && find . -name "mxfp4_preshuffle_gfx1250_tdm.py" | head -n 3'
F=$(docker exec $C bash -c 'cd /app/aiter && find . -name mxfp4_preshuffle_gfx1250_tdm.py | head -n 1')
[ -n "$F" ] || { echo "no epilogue file"; exit 1; }
docker exec $C wc -l /app/aiter/$F
docker exec $C grep -nE 'scatter|p2p|P2P|slot_stride|remote|peer|tdm_store|buffer_store|global_store|store_' /app/aiter/$F | head -n 80
echo "===AISRC3_DONE $(date -Is)"
