#!/bin/bash
# C-rack host (C1), a quiet-window queue (_cx_quietrun.sh): stage 2 alone (./cx_stage2 T 8, GPUs 0-3) at 512, 4K and
# 16K, its GEMM2 sending the rows with TDM scatter stores (the default, CX_YMODE=3) against plain stores of whole
# 512-B rows (CX_YMODE=0), alternated in 3 rounds, checks and CX_STRESS=3 on every run. On C1 the card-to-card writes
# add 420 us to the layer's stage 2 at 16K (run 1113_165159, CX_G2LPROBE), on C3-1 they hid behind GEMM2.
# Start: setsid nohup bash /data/fizhang-cx/_cx_q13.sh > /data/fizhang-cx/quietrun13.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=90 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:250eb7b3,cx_gemm1.hip:99561f96,cx_gemm2.hip:640cb870,cx_stage2.hip:2895c8c8
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,S2T=512+4096+16384,S2POL=8+8:CX_YMODE=0,ROUNDS=3,WAIT=900
exec bash /data/fizhang-cx/_cx_quietrun.sh
