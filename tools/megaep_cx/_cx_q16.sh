#!/bin/bash
# C-rack host (C1), a quiet-window queue (_cx_quietrun.sh): standalone stage 2 at 16K / 4K / 512, default against
# CX_S2PROBE=1 (GEMM2 issues all its loads and stores, no LDS reads or WMMAs: the data-movement floor on this node),
# alternated in each of 2 rounds
# Start: setsid nohup bash /data/fizhang-cx/_cx_q16.sh > /data/fizhang-cx/quietrun16.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:250eb7b3,cx_gemm1.hip:99561f96,cx_gemm2.hip:640cb870,cx_stage2.hip:6c29c657
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,S2T=16384+4096+512,S2POL=8+8:CX_S2PROBE=1,ROUNDS=2,WAIT=900
exec bash /data/fizhang-cx/_cx_quietrun.sh
