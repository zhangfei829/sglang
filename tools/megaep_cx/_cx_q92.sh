cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
S=SKIP_G1=1,SKIP_G2=1,WAIT=900,CELLTRY=3
# stage 2 at 1K (q90: the default 256x128 config 159.7-165.2; staggered sends help 512's 256x64 config by 9.5 us
# and hurt 1K's by 33): 1K with the 256x64 config (CX_PCFG=1), with it and staggered sends, with config 4
#   job 1: one round (these configs' first runs at 1K); job 2: 3 rounds, with the default
export CHAIN_ENV=$S,S2T=1024,S2POL=8:CX_PCFG=1+8:CX_PCFG=1@CX_KST=2+8:CX_PCFG=4,ROUNDS=1
export CHAIN_ENV2=$S,S2T=1024,S2POL=8+8:CX_PCFG=1+8:CX_PCFG=1@CX_KST=2+8:CX_PCFG=4,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q92_DONE $(date -Is)"
