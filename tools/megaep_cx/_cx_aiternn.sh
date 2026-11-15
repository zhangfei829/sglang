#!/bin/bash
# In fizhang-cx, under the chain's gate (all 4 GPUs; the chain's AIT branch with AISH=/cx/_cx_aiternn.sh): a copy of
# AITER's bench_mega_moe.py made by _cx_ainn.py from /app/aiter's (only its per-layer RMSNorm and residual add can be
# dropped; AITER's library untouched), with _cx_aiter.sh's options, in three variants one after another: as AITER's
# (norm + residual: 11), without the norm (01), without both (00). The order rotates from one call to the next.
# _cx_aiternn.sh T [ACC (ignored)]
set -uo pipefail
T=${1:-512}
AIDIR=/app/aiter
B=/cx/aiter_run/bench_mega_moe_cxnn.py
[ "$(md5sum $B | cut -c1-8)" = dd01b26a ] || { echo "ABORT: $B is not dd01b26a"; exit 1; }
PP=""
[ -d /cx/pyext_fd05 ] && PP=/cx/pyext_fd05
export PYTHONPATH=${PP}${PYTHONPATH:+:$PYTHONPATH}
S=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_core/lib/libamd_smi.so.27
[ -e $S ] && export MORI_AMD_SMI_PATH=$S
unset COMBINE_QUANT
mkdir -p /cx/aiter_run && cd /cx/aiter_run || exit 1
echo "AITER $AIDIR $(git -C "$AIDIR" log -1 --format='%h %ci' 2>&1) | bench copy $(md5sum $B | cut -c1-8)"
c=$(cat /cx/aiter_run/ainn_ctr 2>/dev/null || echo 0)
echo $((c + 1)) > /cx/aiter_run/ainn_ctr
case $((c % 3)) in
  0) vs="11 01 00" ;;
  1) vs="01 00 11" ;;
  *) vs="00 11 01" ;;
esac
for v in $vs; do
  n=${v:0:1}
  r=${v:1:1}
  echo "=== AINN variant norm=$n residual=$r T=$T $(date -Is)"
  CX_AINORM=$n CX_AIRES=$r torchrun --standalone --nproc_per_node=4 $B \
    -q a4w4_mxfp4 -e 384 -k 6 -hd 7168 -id 3072 -tpr "$T" --layers "${LAYERS:-4}" \
    --stage1_fused true --stage2_fused true --acc_verify 0 --warmup 5 --iters 5
  echo "=== AINN end norm=$n residual=$r rc=$? $(date -Is)"
done
echo "===AINN_RUN_DONE"
