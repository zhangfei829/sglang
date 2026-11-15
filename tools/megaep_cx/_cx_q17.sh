#!/bin/bash
# C-rack host (C1), a quiet-window queue (_cx_quietrun.sh): the remote-write microbenchmark cx_p2p on 4 GPUs
#   job 1: first run of the new device code, small: 4 MB to each peer, contiguous only
#   job 2: 352 MB to each peer (a 16K stage 2's return per GPU is ~1.06 GB), all patterns
#   job 3: 64 MB to each peer, all patterns
# Start: setsid nohup bash /data/fizhang-cx/_cx_q17.sh > /data/fizhang-cx/quietrun17.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:250eb7b3,cx_gemm1.hip:99561f96,cx_gemm2.hip:640cb870,cx_stage2.hip:6c29c657
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,XDEV=0+1+2+3,XTO=120,XNAME=p2p
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2p.sh+4+0
export CHAIN_ENV2=$X,XCMD=bash+/cx/_cx_p2p.sh+352
export CHAIN_ENV3=$X,XCMD=bash+/cx/_cx_p2p.sh+64
exec bash /data/fizhang-cx/_cx_quietrun.sh
