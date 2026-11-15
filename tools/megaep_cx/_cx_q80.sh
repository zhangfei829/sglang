cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
sed -i 's/\x0d//' _cx_g1par.sh
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:d38abf83,cx_gemm1.hip:99561f96,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
#   job 1: the layer's GEMM1 format (variant 77) standalone at 16K, 300 timed reps of 10 launches: on GPU 0 alone,
#   then on GPUs 0-3 at once (one process a GPU), alternated in 3 rounds
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,G1GPUS=0,G1PAR=1,G1GR=3,MAXH=4,CX_G1REPS=300,WAIT=900,CELLTRY=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q80_DONE $(date -Is)"
