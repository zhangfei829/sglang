cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
hw=$(md5sum next2/cx_wv.hip | cut -c1-8)
[ "$hw" = 0f52cbd4 ] || { echo "ABORT: next2/cx_wv.hip md5 $hw"; echo "===Q85_DONE $(date -Is)"; exit 1; }
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
X=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,WAIT=900,CELLTRY=3,XNAME=wv
#   job 1: the new microbenchmark cx_wv (GPU 0 only, no inter-GPU traffic) alone and small: 100 steps a WG, 60 s cap
export CHAIN_ENV=$X,ROUNDS=1,XTO=60,XCMD=bash+/cx/_cx_wv.sh+100
#   job 2: 2000 steps a WG, 3 rounds: the 128x128 one-wave-a-SIMD shape against format 77's 64x128 x 8 waves
export CHAIN_ENV2=$X,ROUNDS=3,XTO=120,XCMD=bash+/cx/_cx_wv.sh+2000
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q85_DONE $(date -Is)"
