cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# the non-MoE work of a layer of AITER's bench (its RMSNorm + the residual), alone on GPU 0, 512 .. 16K
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0,XNAME=rmsres,ROUNDS=1,XTO=600
export CHAIN_ENV=$X,XCMD=python3+/cx/_cx_rmsres.py+512+1024+2048+4096+8192+16384
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q58_DONE $(date -Is)"
