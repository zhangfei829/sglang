cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=sdma
# copy-engine peer copies spread over more streams a peer (more engines at once?): 352 MB a peer in 16 pieces
export CHAIN_ENV=$X,ROUNDS=3,XTO=900,SDMAMODES=def,SDMASTRS=1+2+4+8+16,XCMD=bash+/cx/_cx_sdma.sh+352+16
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q32_DONE $(date -Is)"
