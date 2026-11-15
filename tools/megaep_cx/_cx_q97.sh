cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:b9b1d994,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
# CX_LCLK=1: each rank's dispatch / GEMM1 / GEMM2 / combine6s inside the layer (wall-clock stamps on its first stream);
# CX_CTS=1 beside it for the barrier waits. 512 first (new kernel), 2 rounds to see whether the slow rank stays
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3,LPOL=0:CX_LCLK=1@CX_CTS=1,LT=512+1024+16384,ROUNDS=2
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q97_DONE $(date -Is)"
