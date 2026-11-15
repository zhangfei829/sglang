#!/bin/bash
# C3-1 host: the queue of 2026-11-13 14:35 for _cx_quietrun.sh (start it after quietrun7 ends). 1 = the layer's GEMM1
# tails (selection 18) with and without the epilogue and the compute (22 = no epilogue, 23 = loads only without the
# epilogue, 24 = loads only), from /cx/kg1p (source md5 17e21b4d: its other 115 kernels have the ISA of /cx/cx_gemm1.hip),
# at 512 / 1K / 2K, 3 rounds: how much of the 31 us between loads only and the full kernel at 1K is the epilogue
export QUIET=90 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:73ebe51d,cx_gemm1.hip:939e8a1f,cx_gemm2.hip:f454b083,cx_stage2.hip:d8b67287
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,G1TS=18+22+23+24,G1TT=512+1024+2048,G1BIN=/cx/kg1p/cx_gemm1,G1MD5=17e21b4d,ROUNDS=3,WAIT=900
exec bash /data/fizhang-cx/_cx_quietrun.sh
