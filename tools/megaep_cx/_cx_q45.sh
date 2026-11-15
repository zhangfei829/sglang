cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:5c3743d1,cx_stage2.hip:e40d252b,cx_p2p.hip:e182344a,_cx_p2p.sh:a31e7b8f
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3
# GEMM2 (config 4, local y) on 224 CUs beside a TDM writer on the other 32 (HSA_CU_MASK), 3 alternated rounds
export CHAIN_ENV=$X,XNAME=cumask,MAXH=2,ROUNDS=1,XTO=1200,CT=16384,PCFG=4,P2PINF=6,WSEC=12,CROUNDS=3,XCMD=bash+/cx/_cx_cumask.sh
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q45_DONE $(date -Is)"
