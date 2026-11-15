cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
# the chain that redoes only the run a neighbor overlapped (CELLTRY), checked in next2/ before this starts
cp next2/_cx_chain.sh . || exit 1
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:d38abf83,cx_gemm1.hip:99561f96,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
A=AIDIR=/app/aiter,AITO=1800
#   jobs 1, 3, 5: the layer's default and AITER at 16K and 4K, one round a job
#   job 2: the layer, 3 rounds: default against CX_DSER=1 (each chunk loads its destinations just before its stores)
#   job 4: the layer, 3 rounds: default against config 4 (CX_PCFG=4) and CX_DSER=1 at 2K / 1K / 512
export CHAIN_ENV=$L,LPOL=0,LT=16384+4096,ROUNDS=1,AIT=16384+4096,$A
export CHAIN_ENV2=$L,LPOL=0+0:CX_DSER=1,LT=16384+8192+4096,ROUNDS=3
export CHAIN_ENV3=$CHAIN_ENV
export CHAIN_ENV4=$L,LPOL=0+0:CX_PCFG=4+0:CX_DSER=1,LT=2048+1024+512,ROUNDS=3
export CHAIN_ENV5=$CHAIN_ENV
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q76_DONE $(date -Is)"
