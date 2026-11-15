#!/bin/bash
# C-rack host (C1), a quiet-window queue (_cx_quietrun.sh): where C1's stage 2 loses its time (C1 1395-1402 us at 16K,
# C3-1 907-995 with the same code and compiler). One job: the layer at 512, 4K and 16K, the default against
# CX_G2LPROBE=1 (every GEMM2 row into this rank's own R, no card-to-card writes, wrong results, checks skipped),
# alternated in 3 rounds.
# FILES: LF sources; cx_layer.hip with CX_XTM on by default and the XT field in the timing line.
# Start: setsid nohup bash /data/fizhang-cx/_cx_q12.sh > /data/fizhang-cx/quietrun12.log 2>&1 &
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=90 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:${LAYER_HASH:?},cx_gemm1.hip:99561f96,cx_gemm2.hip:640cb870,cx_stage2.hip:2895c8c8
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=512+4096+16384,LPOL=0+0:CX_G2LPROBE=1,ROUNDS=3,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
exec bash /data/fizhang-cx/_cx_quietrun.sh
