cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# GEMM1 and GEMM2 side by side on their own CUs (CX_G12PROBE=n: GEMM2 on n CUs, not waiting for GEMM1, wrong
# results) against the same host-planned layer run one after the other; T 2048 alone first (new host code)
export FILES=cx_layer.hip:c3ad0b79,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:dd2694a2
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900
H=0:CX_GPLAN=0
export CHAIN_ENV=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
export CHAIN_ENV2=$L,LPOL=$H@CX_G12PROBE=128,LT=2048,ROUNDS=1
export CHAIN_ENV3=$L,LPOL=$H+$H@CX_G12PROBE=96+$H@CX_G12PROBE=112+$H@CX_G12PROBE=128,LT=16384+4096,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q65_DONE $(date -Is)"
