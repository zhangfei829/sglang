#!/bin/bash
# C3-1 host, a quiet-window queue (_cx_quietrun.sh), run in the foreground: the layer against AITER Mega on this node
# in the same session. AITER: /cx/aiter_main (6a80ddd) with FlyDSL 0.5.0 from /cx/pyext_fd05, bench_mega_moe.py
# unchanged (read and benchmark only).
#   job 1: what AITER's bench puts around its MoE call each layer (RMSNorm + residual add), timed its way, GPU 0
#   job 2: AITER at 512 alone (its JIT caches)
#   jobs 3-5: the layer at 16K and 512, then AITER at 16K and 512 (one round a job, so the two alternate 3 times)
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=3600 TRIES=4
export FILES=cx_layer.hip:4639d712,cx_gemm1.hip:99561f96,cx_gemm2.hip:f454b083,cx_stage2.hip:d765ca96,_cx_normcost.py:754396de
A=AIDIR=/cx/aiter_main,AITO=1800,WAIT=900
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LPOL=0,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,ROUNDS=1
export CHAIN_ENV=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,XCMD=python3+/cx/_cx_normcost.py,XNAME=norm,XTO=300
export CHAIN_ENV2=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,AIT=512,$A
export CHAIN_ENV3=$L,LT=16384+512,AIT=16384+512,$A
export CHAIN_ENV4=$CHAIN_ENV3
export CHAIN_ENV5=$CHAIN_ENV3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q20C_DONE $(date -Is)"
