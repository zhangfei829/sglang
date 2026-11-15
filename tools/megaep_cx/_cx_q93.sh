cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
# the stage-2 testbench's small-T wins in the whole layer (q90: staggered sends at 512 -9.5 us; q92: config 4 at
# 1K -4 us): 512 default vs CX_KST=2, 1K and 2K default vs CX_PCFG=4; 3 rounds each
export CHAIN_ENV=$L,LPOL=0+0:CX_KST=2,LT=512,ROUNDS=3
export CHAIN_ENV2=$L,LPOL=0+0:CX_PCFG=4,LT=1024+2048,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q93_DONE $(date -Is)"
