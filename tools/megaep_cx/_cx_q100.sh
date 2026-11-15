cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=28800 TRIES=8
export FILES=cx_layer.hip:c42b5fb5,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:4d7d2761
# a job a round, 3 rounds: the layer at 1K and 16K, then AITER's bench copy (_cx_aiternn.sh) at 1K and 16K in three
# variants: as AITER's (RMSNorm + residual), without the RMSNorm, without both
A=AIDIR=/app/aiter,AITO=2700,WAIT=900,AISH=/cx/_cx_aiternn.sh,AIT=1024+16384
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LPOL=0,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,CELLTRY=3,LT=1024+16384,ROUNDS=1
export CHAIN_ENV=$L,$A
export CHAIN_ENV2=$L,$A
export CHAIN_ENV3=$L,$A
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q100_DONE $(date -Is)"
