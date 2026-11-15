cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:9de23b7a,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b5d458,cx_stage2.hip:6a877314
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh
A=AIDIR=/app/aiter,AITO=1800,WAIT=900
export CHAIN_ENV=BUILD_ONLY=1
export CHAIN_ENV2=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
# two y tiles (CX_RFLAT=2): the first run alone and small
export CHAIN_ENV3=$S,S2T=512,S2POL=8:CX_RFLAT=2,ROUNDS=1
export CHAIN_ENV4=$S,S2T=16384+4096+512,S2POL=8+8:CX_RFLAT=2,ROUNDS=3
export CHAIN_ENV5=$L,WAIT=900,LPOL=0+0:CX_RFLAT=2,LT=16384+4096+512,ROUNDS=3
export CHAIN_ENV6=$L,LPOL=0+0:CX_RFLAT=2,LT=16384+512,ROUNDS=1,AIT=16384+512,$A
export CHAIN_ENV7=$CHAIN_ENV6
export CHAIN_ENV8=$CHAIN_ENV6
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q22_DONE $(date -Is)"
