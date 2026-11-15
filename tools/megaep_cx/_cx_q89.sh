cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
S=SKIP_G1=1,SKIP_G2=1,WAIT=900,CELLTRY=3
# where a GEMM2 WG's time goes at small T (the timing probe CX_G2TS=1, cx_gemm2.hip P & 4294967296): the stage-2
# testbench at 1K / 512 / 2K, default, default with the probe, config 4 with the probe; one round
export CHAIN_ENV=$S,S2T=1024+512+2048,S2POL=8+8:CX_G2TS=1+8:CX_PCFG=4@CX_G2TS=1,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q89_DONE $(date -Is)"
