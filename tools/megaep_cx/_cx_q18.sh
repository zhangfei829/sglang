#!/bin/bash
# C-rack host (C1), a quiet-window queue (_cx_quietrun.sh): cx_p2p's TDM scatter-store patterns against plain stores
#   job 1: first run of the TDM patterns, small: 4 MB to each peer, patterns 4 and 5
#   job 2: 352 MB to each peer, patterns 1 (plain 16-B stores), 4 and 5 (TDM, as the GEMM2 epilogue)
#   job 3: 64 MB to each peer, the same
# Start: setsid nohup bash /data/fizhang-cx/_cx_q18.sh > /data/fizhang-cx/quietrun18.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:250eb7b3,cx_gemm1.hip:99561f96,cx_gemm2.hip:640cb870,cx_stage2.hip:6c29c657
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,XDEV=0+1+2+3,XTO=120,XNAME=p2p
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2p.sh+4+4+5
export CHAIN_ENV2=$X,XCMD=bash+/cx/_cx_p2p.sh+352+1+4+5
export CHAIN_ENV3=$X,XCMD=bash+/cx/_cx_p2p.sh+64+1+4+5
exec bash /data/fizhang-cx/_cx_quietrun.sh
