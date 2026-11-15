cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:ffabdb11,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:4d7d2761
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900
# job 1: the TDM qdispg's first cell, alone and small (a failure stops the queue)
export CHAIN_ENV=$L,CELLTRY=1,LPOL=0:CX_DTDM=1,LT=512,ROUNDS=1
# job 2: default against CX_DTDM=1, the whole layer and qdispg alone (CX_DPPROBE=1), 3 rounds alternated
export CHAIN_ENV2=$L,CELLTRY=3,LPOL=0+0:CX_DTDM=1+0:CX_DPPROBE=1+0:CX_DTDM=1@CX_DPPROBE=1,LT=1024+8192+16384,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q104_DONE $(date -Is)"
