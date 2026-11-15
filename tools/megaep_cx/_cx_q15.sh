#!/bin/bash
# C-rack host (C1), a quiet-window queue (_cx_quietrun.sh):
#   job 1: what AITER's bench puts around its MoE call each layer (RMSNorm + residual add), timed the bench's way, GPU 0
#   job 2: standalone stage 2 at 16K / 4K / 512, default against CX_S2SEQ=1 (destination rows contiguous; a probe,
#          wrong results), alternated in each of 3 rounds
# Start: setsid nohup bash /data/fizhang-cx/_cx_q15.sh > /data/fizhang-cx/quietrun15.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:250eb7b3,cx_gemm1.hip:99561f96,cx_gemm2.hip:640cb870,cx_stage2.hip:6c29c657
export CHAIN_ENV=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,XCMD=python3+/cx/_cx_normcost.py,XNAME=norm,XTO=300
export CHAIN_ENV2=SKIP_G1=1,SKIP_G2=1,S2T=16384+4096+512,S2POL=8+8:CX_S2SEQ=1,ROUNDS=3,WAIT=900
exec bash /data/fizhang-cx/_cx_quietrun.sh
