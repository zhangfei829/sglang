cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:d9204da7,cx_gemm1.hip:99561f96,cx_gemm2.hip:54a053dd,cx_stage2.hip:57731e9b
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# config 4 with one scatter store an 8-row chunk over the single view of the four receive buffers (CX_RFLAT=1) against
# config 4's store a destination rank (run 1114_142819: its WGs spend 450-489 us of 16K issuing their stores, the
# wave's TDM ops in flight capped at 10 and every chunk waiting for its dst load)
#   job 1: config 4 + CX_RFLAT=1 alone and small (T 2048), its first run
#   job 2: 16K / 4K / 2K, 3 rounds
export CHAIN_ENV=$S,S2T=2048,S2POL=8:CX_PCFG=4@CX_RFLAT=1,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384+4096+2048,S2POL=8:CX_PCFG=4+8:CX_PCFG=4@CX_RFLAT=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q73_DONE $(date -Is)"
