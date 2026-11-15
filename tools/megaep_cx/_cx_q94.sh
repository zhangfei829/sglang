cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:f4face71,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
# job 1: qdispg alone on 256 / 128 / 64 CUs (CX_DPCU), and on 64 and 256 with every store local (CX_DPPROBE=3):
#   does the dispatch keep the link full from a quarter of the CUs? 512 first (a new launch combination)
export CHAIN_ENV=$L,LPOL=0:CX_DPPROBE=1@CX_DPCU=256+0:CX_DPPROBE=1@CX_DPCU=128+0:CX_DPPROBE=1@CX_DPCU=64+0:CX_DPPROBE=3@CX_DPCU=64+0:CX_DPPROBE=3@CX_DPCU=256,LT=512+4096+16384,ROUNDS=1
# job 2: combine6s variants (chunks in flight a thread, grid) and the new 512 default (CX_KST=2 by itself)
export CHAIN_ENV2=$L,LPOL=0+0:CX_CU=2+0:CX_CU=1+0:CX_CGRID=512+0:CX_CGRID=2048,LT=512+4096+16384,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q94_DONE $(date -Is)"
