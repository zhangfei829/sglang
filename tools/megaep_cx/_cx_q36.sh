cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9
# Where the persistent GEMM2's time goes on C1 (one GPU, local y): full, no epilogue, loads only, one expert's weights
# and token tile (L2-resident), no global loads, no weight loads, no weight fragment reads, neither
export CHAIN_ENV=SKIP_G1=1,SKIP_S2=1,WAIT=900,G2POL=8,G2T=16384+4096,G2V=0+1+2+3+4+5+6+7,ROUNDS=2
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q36_DONE $(date -Is)"
