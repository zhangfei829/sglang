cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:c42b5fb5,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:4d7d2761
# SDMA peer copies against CU remote stores, alone and together (_cx_sdpush.sh), 3 rounds
export CHAIN_ENV=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,WAIT=900,XCMD=bash+/cx/_cx_sdpush.sh,XDEV=0+1+2+3,XTO=900,XNAME=sdpush,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q101_DONE $(date -Is)"
