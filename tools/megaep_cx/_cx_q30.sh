cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# the GEMM2 alone (local y) on 256-token tiles (256x256 ns4) against 128-token tiles (256x128 ns4), both with whole
# 512-B row stores, and the default TDM y with staggered stores
export CHAIN_ENV=$S,S2T=16384+4096,S2POL=8:CX_PCFG=0@CX_YMODE=0+8:CX_PCFG=2@CX_YMODE=0+8:CX_KST=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q30_DONE $(date -Is)"
