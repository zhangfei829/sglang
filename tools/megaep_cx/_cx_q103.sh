cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:c42b5fb5,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:4d7d2761
# the dispatch split: the full dispatch (qdispg, xsxp, xsxg), qdispg alone (CX_DPPROBE=1), qdispg and xsxp
# (CX_DPPROBE=2); CX_GPCLK=1: xsxp's own clocks in the last layer
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3,LPOL=0+0:CX_DPPROBE=1+0:CX_DPPROBE=2+0:CX_GPCLK=1,LT=1024+16384,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q103_DONE $(date -Is)"
