cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:55b9b4e2,cx_gemm1.hip:99561f96,cx_gemm2.hip:7a7882e7,cx_stage2.hip:d0f95983
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# GEMM2 + send at 16K against the tile rows (CX_PCFG 1 / 2 / 3 = 64 / 128 / 192 rows: 168 / 84 / 56 units a WG), the
# stores at the unit's end or after k-step 0 of the next unit (CX_KST=1); the 192-row kst kernel first runs alone, small
export CHAIN_ENV=$S,S2T=512,S2POL=8:CX_PCFG=3@CX_KST=1,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384,S2POL=8:CX_PCFG=1+8:CX_PCFG=2+8:CX_PCFG=3+8:CX_PCFG=1@CX_KST=1+8:CX_PCFG=2@CX_KST=1+8:CX_PCFG=3@CX_KST=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q26_DONE $(date -Is)"
