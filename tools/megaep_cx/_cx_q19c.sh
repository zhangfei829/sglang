#!/bin/bash
# C3-1 host, a quiet-window queue (_cx_quietrun.sh), run in the foreground: CX_RUC=1 (the receive buffers R / R1
# uncached, hipDeviceMallocUncached, as mori's symmetric heap) against hipMalloc's coarse-grained R
#   job 1: the first run with uncached R, small: stage 2 at T 512 with CX_RUC=1 alone
#   job 2: stage 2 at 16K / 4K / 512, 3 rounds: default, CX_RUC=1, and the loads + stores only probe with each
#   job 3: the whole layer at 16K and 512, 3 rounds: default, CX_RUC=1
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=3600 TRIES=4
export FILES=cx_layer.hip:4639d712,cx_gemm1.hip:99561f96,cx_gemm2.hip:f454b083,cx_stage2.hip:d765ca96
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
export CHAIN_ENV=$S,S2T=512,S2POL=8:CX_RUC=1,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384+4096+512,S2POL=8+8:CX_RUC=1+8:CX_S2PROBE=1+8:CX_S2PROBE=1@CX_RUC=1,ROUNDS=3
export CHAIN_ENV3=$S,LAYER=1,LAYER_ONLY=1,SKIP_S2=1,LPOL=0+0:CX_RUC=1,LT=16384+512,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q19C_DONE $(date -Is)"
