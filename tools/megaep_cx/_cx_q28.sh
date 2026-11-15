cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:55b9b4e2,cx_gemm1.hip:99561f96,cx_gemm2.hip:e92fdf8a,cx_stage2.hip:d0f95983
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# the persistent GEMM2 on fewer WGs (CX_NWG, one a CU, the other CUs idle): how much slower is the local-y GEMM2, and
# the one sending y, when 32 / 64 / 96 CUs are left for dedicated senders
export CHAIN_ENV=BUILD_ONLY=1
export CHAIN_ENV2=BUILD_ONLY=1,LAYER=1,LAYER_ONLY=1
export CHAIN_ENV3=$S,S2T=512,S2POL=8:CX_KST=1@CX_NWG=160,ROUNDS=1
export CHAIN_ENV4=$S,S2T=16384,S2POL=8:CX_KST=1+8:CX_KST=1@CX_NWG=224+8:CX_KST=1@CX_NWG=192+8:CX_KST=1@CX_NWG=160,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q28_DONE $(date -Is)"
