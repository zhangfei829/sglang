cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# the layer's new default (GEMM2 config 4 from 4096 tokens) against AITER at 16K, three more rounds in turn; 2K keeps
# config 2 (a check that the default did not move there)
export FILES=cx_layer.hip:d9204da7,cx_gemm1.hip:99561f96,cx_gemm2.hip:994f912b,cx_stage2.hip:ee350ce9
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900
A=AIDIR=/app/aiter,AITO=1800,WAIT=900
export CHAIN_ENV=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
export CHAIN_ENV2=$L,LPOL=0,LT=16384+4096+2048,ROUNDS=1,AIT=16384,$A
export CHAIN_ENV3=$CHAIN_ENV2
export CHAIN_ENV4=$CHAIN_ENV2
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q71_DONE $(date -Is)"
