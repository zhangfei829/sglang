#!/bin/bash
# C-rack host (C1), a quiet-window queue (_cx_quietrun.sh): the layer against AITER Mega on the same node, alternated.
# AITER: the image's /app/aiter (bench_mega_moe.py unchanged, read and benchmark only), MORI /app/mori, FlyDSL 0.5.0.
#   job 1: AITER at 512 alone (the first run on this image, its JIT caches)
#   jobs 2-4: the layer at 16K and 512, then AITER at 16K and 512 (one round a job, so the two alternate 3 times)
# Start: setsid nohup bash /data/fizhang-cx/_cx_q14.sh > /data/fizhang-cx/quietrun14.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:250eb7b3,cx_gemm1.hip:99561f96,cx_gemm2.hip:640cb870,cx_stage2.hip:2895c8c8
A=AIDIR=/app/aiter,AITO=1800,WAIT=900
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LPOL=0,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,ROUNDS=1
export CHAIN_ENV=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,AIT=512,$A
export CHAIN_ENV2=$L,LT=16384+512,AIT=16384+512,$A
export CHAIN_ENV3=$CHAIN_ENV2
export CHAIN_ENV4=$CHAIN_ENV2
exec bash /data/fizhang-cx/_cx_quietrun.sh
