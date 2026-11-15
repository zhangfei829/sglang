cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:f4face71,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
# the 1K layer's kernel timeline (rocprofv3 kernel trace of our own cx_layer, no AITER): each stage's kernel time and
# the gaps between stages, per GPU; 2K beside it
export CHAIN_ENV=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=1,LTIME=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3,LPOL=0,LT=1024+2048,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q95_DONE $(date -Is)"
