cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# the GPU plan (xsxu_wg) for 256 or 512 GEMM2 WGs, so the layer can run GEMM2 config 4 (two WGs a CU, stage 2 1333-1338
# us at 16K in run 1114_095858 against 1409-1416): first alone and small, then against the default and AITER in turn
export FILES=cx_layer.hip:efbc9902,cx_gemm1.hip:99561f96,cx_gemm2.hip:994f912b,cx_stage2.hip:ee350ce9
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900
A=AIDIR=/app/aiter,AITO=1800,WAIT=900
export CHAIN_ENV=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
export CHAIN_ENV2=$L,LPOL=0+0:CX_PCFG=4,LT=512,ROUNDS=1
export CHAIN_ENV3=$L,LPOL=0+0:CX_PCFG=4,LT=16384+4096,ROUNDS=1,AIT=16384+4096,$A
export CHAIN_ENV4=$CHAIN_ENV3
export CHAIN_ENV5=$CHAIN_ENV3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q70_DONE $(date -Is)"
