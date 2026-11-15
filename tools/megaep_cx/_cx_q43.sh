cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:5c3743d1,cx_stage2.hip:e40d252b,cx_p2p.hip:bf46a4d3
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# stage 2 (GEMM2 pushing y to the peers, then the reduce) with config 4: first alone and small
export CHAIN_ENV=$S,S2T=512,S2POL=8:CX_PCFG=4@CX_YMODE=3,ROUNDS=1
# against the best so far (KST) and config 2 with TDM y (the same tile from one WG a CU)
export CHAIN_ENV2=$S,S2T=16384+4096,S2POL=8:CX_KST=1+8:CX_PCFG=4@CX_YMODE=3+8:CX_PCFG=2@CX_YMODE=3,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q43_DONE $(date -Is)"
