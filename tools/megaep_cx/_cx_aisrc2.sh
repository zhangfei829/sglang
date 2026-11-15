#!/bin/bash
# C-rack host, read only (no GPU): the docstrings and layout notes of the image AITER gfx1250 Mega return path.
cd /tmp || exit 1
C=fizhang-cx
D=/app/aiter/aiter/ops/flydsl/kernels/mega_moe_gfx1250
docker exec $C bash -c "ls $D $D/stages; wc -l $D/*.py $D/stages/*.py | tail -n 30"
echo "--- stages/combine_fused.py 1-130"
docker exec $C sed -n '1,130p' $D/stages/combine_fused.py
echo "--- types.py 1-130"
docker exec $C sed -n '1,130p' $D/types.py
echo "--- transport.py 1-140"
docker exec $C sed -n '1,140p' $D/transport.py
echo "===AISRC2_DONE $(date -Is)"
