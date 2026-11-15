#!/bin/bash
# C3-1 host: the queue of 2026-11-13 14:30 for _cx_quietrun.sh. 1 = the layer at every size with the new defaults
# (CX_GPLAN on, 2K by merged GEMM1, CX_G2IW on) and with CX_G2IW=0, 3 rounds: the delivery table and the idle-wave
# skip at 2K, where the layer had not been measured with it
export QUIET=90 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:73ebe51d,cx_gemm1.hip:939e8a1f,cx_gemm2.hip:f454b083,cx_stage2.hip:d8b67287
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=512+1024+2048+4096+8192+16384,LPOL=0+0:CX_G2IW=0,ROUNDS=3,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
exec bash /data/fizhang-cx/_cx_quietrun.sh
