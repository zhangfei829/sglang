#!/bin/bash
# C3-1 host: the queue of 2026-11-13 23:00 for _cx_quietrun.sh. 1 = the layer at 16K, 3 rounds: the default (GPU plan,
# dedup 1, GEMM1 gathers the codes through xrow, grids sized by bounds) / host plan with dedup 2 / host plan with dedup 1
# (both gather, exact grids) / host plan without dedup (no gather; dispatch sends every pick): what the gather and the
# bound grids cost GEMM1 (in-layer 1130-1143 us vs 1021-1041 standalone). 2 = 8K / 16K, 3 rounds: the default / the
# dispatch concurrent with GEMM1 (CX_OVLPROBE, wrong results): the ceiling of overlapping the two
export QUIET=90 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:73ebe51d,cx_gemm1.hip:939e8a1f,cx_gemm2.hip:f454b083,cx_stage2.hip:d8b67287
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=16384,LPOL=0+0:CX_GPLAN=0+0:CX_GPLAN=0@CX_DEDUP=1+0:CX_GPLAN=0@CX_DEDUP=0,ROUNDS=3,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
export CHAIN_ENV2=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LT=8192+16384,LPOL=0+0:CX_OVLPROBE=1,ROUNDS=3,WAIT=900,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
exec bash /data/fizhang-cx/_cx_quietrun.sh
