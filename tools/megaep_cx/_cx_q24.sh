cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:697a71b9,cx_gemm1.hip:99561f96,cx_gemm2.hip:e3e2d5bc,cx_stage2.hip:078b5aa4
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
export CHAIN_ENV=BUILD_ONLY=1
export CHAIN_ENV2=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
# GEMM2 waits for a unit's TDM y stores at k-step CX_KWAIT of the next unit: the first run alone and small
export CHAIN_ENV3=$S,S2T=512,S2POL=8:CX_KWAIT=0,ROUNDS=1
export CHAIN_ENV4=$S,S2T=16384+4096+512,S2POL=8+8:CX_KWAIT=0+8:CX_KWAIT=1+8:CX_KWAIT=2+8:CX_KWAIT=4+8:CX_KWAIT=8,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q24_DONE $(date -Is)"
