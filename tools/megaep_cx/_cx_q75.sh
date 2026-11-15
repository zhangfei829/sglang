cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
cp next2/cx_gemm2.hip next2/cx_stage2.hip next2/cx_layer.hip . || exit 1
export QUIET=30 MAXW=14400 TRIES=4
# every TDM push GEMM2 now loads its chunks' destinations at once before the y writes; CX_DSER=1 = the old way
export FILES=cx_layer.hip:d38abf83,cx_gemm1.hip:99561f96,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900
A=AIDIR=/app/aiter,AITO=1800,WAIT=900
#   job 1: the first runs of the 8-wave configs (1 at 512, 2 at 1K) this way, stage 2 alone and small
#   job 2: stage 2 at 2K / 1K / 512, 3 rounds: the default config against config 4
#   job 3: the layer at 512 alone
#   job 4: the layer, 3 rounds: default against CX_DSER=1, 16K to 512
#   jobs 5-7: the layer's default and AITER at 16K and 4K, one round a job
export CHAIN_ENV=$S,S2T=512+1024,S2POL=8,ROUNDS=1
export CHAIN_ENV2=$S,S2T=2048+1024+512,S2POL=8+8:CX_PCFG=4,ROUNDS=3
export CHAIN_ENV3=$L,LPOL=0,LT=512,ROUNDS=1
export CHAIN_ENV4=$L,LPOL=0+0:CX_DSER=1,LT=16384+8192+4096+2048+1024+512,ROUNDS=3
export CHAIN_ENV5=$L,LPOL=0,LT=16384+4096,ROUNDS=1,AIT=16384+4096,$A
export CHAIN_ENV6=$CHAIN_ENV5
export CHAIN_ENV7=$CHAIN_ENV5
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q75_DONE $(date -Is)"
