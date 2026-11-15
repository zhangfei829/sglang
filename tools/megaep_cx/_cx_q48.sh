cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:695d351b,cx_stage2.hip:ded1d977
# which CUs a stream CU mask (hipExtStreamCreateWithCUMask) leaves a kernel, GPU 0 only
export CHAIN_ENV=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0,XNAME=cmprobe,ROUNDS=1,XTO=300,XCMD=bash+/cx/_cx_cmprobe.sh
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q48_DONE $(date -Is)"
