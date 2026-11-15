cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
# the GEMM2 timing probe (CX_G2TS, cx_gemm2.hip P & 4294967296): every delivered kernel's ISA is unchanged by it
# (96 layer kernels, 86 stage-2 bench kernels, /cx/kts)
cp next/cx_gemm2.hip next/cx_stage2.hip . || exit 1
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:d9204da7,cx_gemm1.hip:99561f96,cx_gemm2.hip:54a053dd,cx_stage2.hip:57731e9b
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
#   job 1: the timed config-4 kernels alone and small (T 2048), their first run
#   job 2: 16K and 4K
export CHAIN_ENV=$S,S2T=2048,S2POL=8:CX_PCFG=4@CX_G2TS=1,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384+4096,S2POL=8:CX_PCFG=4@CX_G2TS=1,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q72_DONE $(date -Is)"
