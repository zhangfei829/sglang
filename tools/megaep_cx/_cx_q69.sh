cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:0ca3f308,cx_gemm1.hip:99561f96,cx_gemm2.hip:994f912b,cx_stage2.hip:ee350ce9
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# does C1's push penalty (GEMM2+send minus GEMM2 local y, ~450 us at 16K) grow with the bytes GEMM2 loads? token tiles
# of 64 (CX_PCFG=1: weights read 16 times at 16K), 128 (default c2: 8 times) and 192 (CX_PCFG=3: 5.3 times), all with
# TDM y; and staggered stores (CX_KST=1) on 128 and 192
#   job 1: 256x192 TDM y alone and small (T 2048), its first run on C1
#   job 2: 16K / 4K, 3 rounds
export CHAIN_ENV=$S,S2T=2048,S2POL=8:CX_PCFG=3,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384+4096,S2POL=8+8:CX_PCFG=1+8:CX_PCFG=3+8:CX_KST=1+8:CX_PCFG=3@CX_KST=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q69_DONE $(date -Is)"
