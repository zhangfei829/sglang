cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
# what bounds the dispatch at 16K / 4K (CX_DPPROBE: 1 = qdispg alone, 2 = qdispg and xsxp, 3 = qdispg alone with
# every store to this rank's own buffers: the same stores without the link); one round
export CHAIN_ENV=$L,LPOL=0:CX_DPPROBE=1+0:CX_DPPROBE=3+0:CX_DPPROBE=2,LT=16384+4096,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q91_DONE $(date -Is)"
