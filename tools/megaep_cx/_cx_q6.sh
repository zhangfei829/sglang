#!/bin/bash
# C3-1 host: the queue of 2026-11-13 13:00 for _cx_quietrun.sh. 1 = the layer at 1K / 2K, GPU plan with GEMM1 by flags
# (the default there) and merged (CX_G1ONE), 4 rounds: 3 of 6 runs at 2K by flags took ~1000 us in run 1113_125133;
# 2 = a kernel trace of 2K by flags (which GEMM1 kernel starts late or runs long); 3 = the GEMM2 probes V0 / V2 / V4-V7
# at 1K / 16K; 4 = the GEMM1 tail probes (selections 6 and 18 with their probes 15-17 / 19-21, from /cx/kg1n) at
# 512 / 1K / 2K; 5 = GEMM2 idle waves at 512 / 1K / 2K; 6 = the layer at 512 / 1K / 8K / 16K (base, CX_G2IW, CX_CTS)
export QUIET=90 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:308547b6,cx_gemm1.hip:939e8a1f,cx_gemm2.hip:f454b083,cx_stage2.hip:54a3926a
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=1024+2048,LPOL=0:CX_GPLAN=1+0:CX_GPLAN=1@CX_G1ONE=1@CX_G1FLAG=0,ROUNDS=4,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
export CHAIN_ENV2=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=2048,LPOL=0:CX_GPLAN=1,ROUNDS=3,WAIT=900,LTIME=0,LPROF=1
export CHAIN_ENV3=SKIP_G1=1,SKIP_S2=1,G2T=1024+16384,G2POL=8,G2V=0+2+4+5+6+7,ROUNDS=3,WAIT=900
export CHAIN_ENV4=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,G1TS=6+15+16+17+18+19+20+21,G1TT=512+1024+2048,G1BIN=/cx/kg1n/cx_gemm1,G1MD5=30cf405a,ROUNDS=3,WAIT=900
export CHAIN_ENV5=SKIP_G1=1,SKIP_S2=1,G2T=512+1024+2048,G2POL=8+8:CX_G2IW=1,G2V=0,ROUNDS=3,WAIT=900
export CHAIN_ENV6=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=512+1024+8192+16384,LPOL=0:CX_GPLAN=1+0:CX_GPLAN=1@CX_G2IW=1+0:CX_GPLAN=1@CX_CTS=1,ROUNDS=3,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
exec bash /data/fizhang-cx/_cx_quietrun.sh
