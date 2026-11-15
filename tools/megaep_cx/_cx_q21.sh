#!/bin/bash
# C1 host, a quiet-window queue (_cx_quietrun.sh), run under nohup: GEMM2's single-view scatter (CX_RFLAT=1: one TDM
# store an 8-row chunk over one view of all four receive buffers, cx_gemm2.hip P & 2097152) against the default (one
# store per destination rank present) on the node where the default's remote writes are slow; then the layer against
# AITER Mega (the image's /app/aiter, as _cx_q14.sh), alternated.
#   jobs 1-2: build /cx/k (cx_gemm2, cx_stage2) and /cx/kl (cx_layer); no GPU
#   job 3: the first TDM 2-rows-a-store runs, small: cx_p2p 4 MB a peer, patterns 4 5 6 7
#   job 4: the first single-view run, small: stage 2 at T 512 with CX_RFLAT=1 alone
#   job 5: stage 2 at 16K / 4K / 512, 3 rounds: default, CX_RFLAT=1, and the loads + stores only probe with each
#   job 6: the whole layer at 16K and 512, 3 rounds: default, CX_RFLAT=1
#   jobs 7-9: the layer (default, CX_RFLAT=1) at 16K and 512, then AITER at 16K and 512, one round a job
#   jobs 10-11: cx_p2p 352 MB a peer, patterns 1 4 5 6 7; then uncached regions (CX_P2PUC=1), patterns 1 4 6
# Ends with ===Q21_DONE.
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:b9697eeb,cx_gemm1.hip:99561f96,cx_gemm2.hip:5e0802e9,cx_stage2.hip:ec9f2192,cx_p2p.hip:970e4488
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,XDEV=0+1+2+3,XNAME=p2p
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
A=AIDIR=/app/aiter,AITO=1800,WAIT=900
export CHAIN_ENV=BUILD_ONLY=1
export CHAIN_ENV2=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
export CHAIN_ENV3=$X,XTO=120,XCMD=bash+/cx/_cx_p2p.sh+4+4+5+6+7
export CHAIN_ENV4=$S,S2T=512,S2POL=8:CX_RFLAT=1,ROUNDS=1
export CHAIN_ENV5=$S,S2T=16384+4096+512,S2POL=8+8:CX_RFLAT=1+8:CX_S2PROBE=1+8:CX_S2PROBE=1@CX_RFLAT=1,ROUNDS=3
export CHAIN_ENV6=$L,WAIT=900,LPOL=0+0:CX_RFLAT=1,LT=16384+512,ROUNDS=3
export CHAIN_ENV7=$L,LPOL=0+0:CX_RFLAT=1,LT=16384+512,ROUNDS=1,AIT=16384+512,$A
export CHAIN_ENV8=$CHAIN_ENV7
export CHAIN_ENV9=$CHAIN_ENV7
bash /data/fizhang-cx/_cx_quietrun.sh
rc=$?
if [ "$rc" != 0 ]; then
  echo "queue rc=$rc: the p2p part is skipped"
  echo "===Q21_DONE $(date -Is)"
  exit "$rc"
fi
echo "=== p2p, 352 MB"
export CHAIN_ENV=$X,XTO=300,XCMD=bash+/cx/_cx_p2p.sh+352+1+4+5+6+7
export CHAIN_ENV2=$X,XTO=300,CX_P2PUC=1,XCMD=bash+/cx/_cx_p2p.sh+352+1+4+6
unset CHAIN_ENV3 CHAIN_ENV4 CHAIN_ENV5 CHAIN_ENV6 CHAIN_ENV7 CHAIN_ENV8 CHAIN_ENV9
mkdir -p quietrun_q21a
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" quietrun_q21a/; done
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q21_DONE $(date -Is)"
