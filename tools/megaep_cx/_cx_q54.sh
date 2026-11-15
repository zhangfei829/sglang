cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:a54f3eb7
# alternated rounds at 16K and 4K: c4 push against the forwarder (dst entries in LDS) on 56 and 64 CUs
C4=8:CX_PCFG=4@CX_YMODE=3
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=16384+4096,S2POL=$C4+$C4@CX_FWD=56+$C4@CX_FWD=64,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q54_DONE $(date -Is)"
