cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:d38abf83,cx_gemm1.hip:99561f96,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
A=AIDIR=/app/aiter,AITO=1800
#   job 1: standalone GEMM1 on GPU 0 at 16K, 3 rounds alternated: 72 = all-late cvt8, 73 = 72 without exp / rcp,
#   74 = 72 without h stores (probes), 76 = 72 hblk, 77 = 76 swz (the layer's format); then AITER's non-MoE work
#   (RMSNorm + residual, _cx_rmsres.py) at every size, 3 rounds
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,G1VS=72+73+74+76+77,G1TT=16384,ROUNDS=3,WAIT=900,CELLTRY=3,XCMD=python3+/cx/_cx_rmsres.py+16384+8192+4096+2048+1024+512,XNAME=rmsres,XTO=600
#   jobs 2-4: the layer (default) and AITER Mega at 8K / 2K / 1K / 512, one round each
export CHAIN_ENV2=$L,LPOL=0,LT=8192+2048+1024+512,ROUNDS=1,AIT=8192+2048+1024+512,$A
export CHAIN_ENV3=$CHAIN_ENV2 CHAIN_ENV4=$CHAIN_ENV2
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q79_DONE $(date -Is)"
