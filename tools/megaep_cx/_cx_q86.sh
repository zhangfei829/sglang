cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
hb=$(md5sum /data/fizhang-cx/kg89/cx_gemm1.hip | cut -c1-8)
[ "$hb" = dec2df87 ] || { echo "ABORT: kg89/cx_gemm1.hip md5 $hb"; echo "===Q86_DONE $(date -Is)"; exit 1; }
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
G=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,G1BIN=/cx/kg89/cx_gemm1,WAIT=900,CELLTRY=3
#   job 1: the standalone GEMM1 (/cx/kg89, source md5 dec2df87) with format 77's loads by TDM (new combinations, checked):
#   89 padded rows + TDM1 (one data TDM a wave a stage, scales by async loads), 90 the same with burst scale loads,
#   91 padded rows with 77's async loads, 92 padded rows + TDM (three a wave a stage); alone and small first: 2K, 1 round
export CHAIN_ENV=$G,G1VS=89+90+91+92,G1TT=2048,ROUNDS=1
#   job 2: 77 against 89-92 at 16K and 8K, 3 rounds alternated
export CHAIN_ENV2=$G,G1VS=77+89+90+91+92,G1TT=16384+8192,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q86_DONE $(date -Is)"
