cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
h=$(git hash-object --no-filters next2/cx_layer.hip)
[ "${h:0:8}" = 383c60d7 ] || { echo "ABORT: next2/cx_layer.hip is $h"; echo "===Q81_DONE $(date -Is)"; exit 1; }
cp next2/cx_layer.hip cx_layer.hip
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:383c60d7,cx_gemm1.hip:99561f96,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
#   job 1: the layer, 3 rounds, the dispatch's own timing split: default (qdispg, xsxp, xsxg) against CX_DPPROBE=1
#   (qdispg alone), 2 (qdispg and xsxp), 3 (qdispg alone, every store local: no link traffic), 16K / 8K / 4K
export CHAIN_ENV=$L,LPOL=0+0:CX_DPPROBE=1+0:CX_DPPROBE=2+0:CX_DPPROBE=3,LT=16384+8192+4096,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q81_DONE $(date -Is)"
