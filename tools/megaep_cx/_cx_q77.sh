cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:d38abf83,cx_gemm1.hip:99561f96,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
#   job 1: the layer, 3 rounds: default against CX_OVLPROBE=1 (the dispatch on another stream, GEMM1 not waiting for
#   it: wrong results, the ceiling of overlapping the two), 16K / 8K / 4K
export CHAIN_ENV=$L,LPOL=0+0:CX_OVLPROBE=1,LT=16384+8192+4096,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q77_DONE $(date -Is)"
