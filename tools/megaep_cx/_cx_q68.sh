cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:0ca3f308,cx_gemm1.hip:99561f96,cx_gemm2.hip:994f912b,cx_stage2.hip:ee350ce9
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# why stage 2 is ~45% slower on C1 than on C3-1 while AITER's is not: (a) AITER waits for a tile's scatter stores
# right after issuing them (CX_WST=1: no remote store in flight while the next unit loads), (b) AITER scatters into
# VMM-mapped memory (CX_VMM=1: hipMemCreate R / R1), (c) uncached R / R1 (CX_RUC=1, never measured on C1)
#   job 1: the new code alone and small, T 512
#   job 2: 16K / 4K, default against the three, 3 rounds
export CHAIN_ENV=$S,S2T=512,S2POL=8:CX_WST=1+8:CX_VMM=1,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384+4096,S2POL=8+8:CX_WST=1+8:CX_VMM=1+8:CX_RUC=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q68_DONE $(date -Is)"
