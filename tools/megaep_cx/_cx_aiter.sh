#!/bin/bash
# In fizhang-cx, under the chain's gate (all 4 GPUs): AITER's own op_tests/multigpu_tests/bench_mega_moe.py, unchanged,
# Mega path (stage1_fused + stage2_fused), a4w4_mxfp4, 384 experts (96 a rank), top-6, uniform routing, bf16 combine
# wire, LAYERS layers in one graph. _cx_aiter.sh T [ACC_VERIFY]
# AIDIR: the AITER tree (default /cx/aiter_main, a checkout put first on PYTHONPATH; /app/aiter: the image's own install)
set -uo pipefail
T=${1:-512}
ACC=${2:-0}
AIDIR=${AIDIR:-/cx/aiter_main}
PP=""
[ -d /cx/pyext_fd05 ] && PP=/cx/pyext_fd05
[ "$AIDIR" != /app/aiter ] && PP=${PP:+$PP:}$AIDIR
export PYTHONPATH=${PP}${PYTHONPATH:+:$PYTHONPATH}
S=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib/libamd_smi.so.27
[ -e $S ] && export MORI_AMD_SMI_PATH=$S
unset COMBINE_QUANT
mkdir -p /cx/aiter_run && cd /cx/aiter_run || exit 1
echo "AITER $AIDIR $(git -C "$AIDIR" log -1 --format='%h %ci' 2>&1)"
python3 -c 'import flydsl, mori; print("flydsl", flydsl.__file__, "| mori", mori.__file__)' 2>&1 | tail -n 3
torchrun --standalone --nproc_per_node=4 "$AIDIR"/op_tests/multigpu_tests/bench_mega_moe.py \
  -q a4w4_mxfp4 -e 384 -k 6 -hd 7168 -id 3072 -tpr "$T" --layers "${LAYERS:-4}" \
  --stage1_fused true --stage2_fused true --acc_verify "$ACC" --warmup 5 --iters 5
