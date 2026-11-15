cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:fb9abaa0
# the pipelined forwarder (16 waves, 5 buffers, 2 units ahead) alone and small, timing its waits
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=512,S2POL=8:CX_PCFG=4@CX_YMODE=3@CX_FWD=32@CX_FWDTS=1,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q46_DONE $(date -Is)"
