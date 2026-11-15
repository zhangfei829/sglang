cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:c42b5fb5,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
# CX_LCLK=1 (stamps on the right device now): each rank's dispatch / GEMM1 / GEMM2 / combine6s inside the layer, with
# CX_CTS=1's barrier waits beside it; 512 first, 2 rounds
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3,LPOL=0:CX_LCLK=1@CX_CTS=1,LT=512+1024+16384,ROUNDS=2
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q98_DONE $(date -Is)"
