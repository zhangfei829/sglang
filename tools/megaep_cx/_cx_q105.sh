cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:cd9decf8,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:4d7d2761
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900
# job 1: the new xsxp (every thread of WG 0 writes the GEMM1 tiles) alone and small (a failure stops the queue)
export CHAIN_ENV=$L,CELLTRY=1,LPOL=0,LT=512,ROUNDS=1
# job 2: new against the old way (CX_GXT0=1), the whole layer and qdispg + xsxp alone (CX_DPPROBE=2), 3 rounds
export CHAIN_ENV2=$L,CELLTRY=3,LPOL=0+0:CX_GXT0=1+0:CX_DPPROBE=2+0:CX_GXT0=1@CX_DPPROBE=2,LT=1024+8192+16384,ROUNDS=3
# job 3: xsxp's clocks at 16K, both ways
export CHAIN_ENV3=$L,CELLTRY=3,LPOL=0:CX_GPCLK=1+0:CX_GXT0=1@CX_GPCLK=1,LT=16384,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q105_DONE $(date -Is)"
