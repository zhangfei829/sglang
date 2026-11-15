cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# GEMM2 with split waves (CX_XS=1: waves 0-3 issue every global load, waves 4-7 every staggered y store) against the
# staggered stores alone (CX_KST=1), on the 256x128 (default from 1K) and 256x192 tiles; the first split run alone
export CHAIN_ENV=BUILD_ONLY=1
export CHAIN_ENV2=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
export CHAIN_ENV3=$S,S2T=1024,S2POL=8:CX_KST=1@CX_XS=1,ROUNDS=1
export CHAIN_ENV4=$S,S2T=16384,S2POL=8:CX_KST=1+8:CX_KST=1@CX_XS=1+8:CX_PCFG=3@CX_KST=1+8:CX_PCFG=3@CX_KST=1@CX_XS=1,ROUNDS=3
export CHAIN_ENV5=$S,S2T=4096+1024,S2POL=8:CX_KST=1+8:CX_KST=1@CX_XS=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q29_DONE $(date -Is)"
