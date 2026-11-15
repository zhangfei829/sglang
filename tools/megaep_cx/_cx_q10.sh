#!/bin/bash
# C3-1 host, a quiet-window queue (_cx_quietrun.sh): CX_XTM=1 (XT token-major: the dispatch writes each (token, rank)
# as one contiguous 3840-B row, GEMM1 reads it with G1Args::xp) against the default K-blocked planes.
#   job 1: the new device code alone and small (T 512, CX_XTM=1, one round; the chain stops on any failed check)
#   job 2: 16K, 8K, 4K, default and CX_XTM=1 alternated, 3 rounds
#   job 3: 512, 1K, 2K, the same
# Older quietrun_*.log files move to quietrun_old/<time>/ first (the tries overwrite them).
# Start: nohup bash /data/fizhang-cx/_cx_q10.sh > /data/fizhang-cx/quietrun10.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=90 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:1115244e,cx_gemm1.hip:99561f96,cx_gemm2.hip:f454b083,cx_stage2.hip:d8b67287
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=512,LPOL=0:CX_XTM=1,ROUNDS=1,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
export CHAIN_ENV2=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=16384+8192+4096,LPOL=0+0:CX_XTM=1,ROUNDS=3,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
export CHAIN_ENV3=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=512+1024+2048,LPOL=0+0:CX_XTM=1,ROUNDS=3,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
exec bash /data/fizhang-cx/_cx_quietrun.sh
