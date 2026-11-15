cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
cp next/cx_gemm2.hip next/cx_stage2.hip . || exit 1
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:d9204da7,cx_gemm1.hip:99561f96,cx_gemm2.hip:11ad23d4,cx_stage2.hip:e89c0ad3
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# config 4 push with every chunk's destinations loaded at once before the y writes (CX_DPRE=1, cx_gemm2.hip
# P & 8589934592; each chunk otherwise waits for its own dst load right before its stores)
#   job 1: CX_DPRE=1 alone and small (T 2048), its first run
#   job 2: 16K / 4K / 2K, 3 rounds: config 4, + CX_DPRE=1, + CX_DPRE=1 with the single view (CX_RFLAT=1)
#   job 3: 16K, the timing probe of config 4 + CX_DPRE=1 (where a WG's time goes)
export CHAIN_ENV=$S,S2T=2048,S2POL=8:CX_PCFG=4@CX_DPRE=1,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384+4096+2048,S2POL=8:CX_PCFG=4+8:CX_PCFG=4@CX_DPRE=1+8:CX_PCFG=4@CX_DPRE=1@CX_RFLAT=1,ROUNDS=3
export CHAIN_ENV3=$S,S2T=16384,S2POL=8:CX_PCFG=4@CX_DPRE=1@CX_G2TS=1,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q74_DONE $(date -Is)"
