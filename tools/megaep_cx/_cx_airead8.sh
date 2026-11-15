#!/bin/bash
# C1 host, read only: AITER mxfp4_preshuffle_gfx1250_tdm.py: the deferred C wait, the persistent grid, the tensor waits
# around the EP scatter, and the a4w4 stage-2 tuning rows that the MoE uses
C=fizhang-cx
docker exec $C bash -lc 'cd /app/aiter || exit 3; f=aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py; grep -nE "defer_c_wait|persistent|tensor_wait|num_cu|cu_count|CU_COUNT|grid=|gx =|gy =|_drain|drain" $f | head -n 90; echo ---; sed -n 440,500p $f'
echo "===AIREAD8_DONE"
