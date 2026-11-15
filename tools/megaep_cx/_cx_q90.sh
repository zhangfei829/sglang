cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
S=SKIP_G1=1,SKIP_G2=1,WAIT=900,CELLTRY=3
# stage 2 at small T, where the sends add ~35 us to GEMM2 (1K: 155.1 vs local 120.4): two y tiles (CX_RFLAT=2),
# staggered sends (CX_KST=2), early refill (CX_G2ER=1), against the default
#   job 1: the three alone at T 512, one round (their first runs at this T)
#   job 2: 1K and 512, 3 rounds
export CHAIN_ENV=$S,S2T=512,S2POL=8:CX_RFLAT=2+8:CX_KST=2+8:CX_G2ER=1,ROUNDS=1
export CHAIN_ENV2=$S,S2T=1024+512,S2POL=8+8:CX_RFLAT=2+8:CX_KST=2+8:CX_G2ER=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q90_DONE $(date -Is)"
