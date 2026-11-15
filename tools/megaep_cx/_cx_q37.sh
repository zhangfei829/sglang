cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9
# The same probes (full, no epilogue, loads only, one expert) on 256-token tiles (256x256 ns4) against 128-token tiles
# (256x128 ns4), both with whole 512-B row stores: does halving the weight bytes a token lower the loads-only floor?
export CHAIN_ENV=SKIP_G1=1,SKIP_S2=1,WAIT=900,G2POL=8:CX_PCFG=0@CX_YMODE=0+8:CX_PCFG=2@CX_YMODE=0,G2T=16384+4096,G2V=0+1+2+3,ROUNDS=2
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q37_DONE $(date -Is)"
