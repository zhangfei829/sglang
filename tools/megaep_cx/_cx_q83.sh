cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
hb=$(md5sum /data/fizhang-cx/kg77/cx_gemm1.hip | cut -c1-8)
[ "$hb" = add94d64 ] || { echo "ABORT: kg77/cx_gemm1.hip md5 $hb"; echo "===Q83_DONE $(date -Is)"; exit 1; }
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:3db21f4d,cx_gemm1.hip:91f41c01,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
#   job 1: the standalone GEMM1 (/cx/kg77, source md5 add94d64) at 16K on GPU 0, 3 rounds alternated: 77 (the layer's
#   format) and 77 without its parts: 78 no epilogue, 79 no LDS reads (loads + WMMA), 80 no WMMA (loads + LDS reads),
#   81 WMMA only, 82 LDS reads only, 83 no loads (LDS reads + WMMA + epilogue); 78-83 are probes (wrong results)
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,G1BIN=/cx/kg77/cx_gemm1,G1VS=77+78+79+80+81+82+83,G1TT=16384,ROUNDS=3,WAIT=900,CELLTRY=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q83_DONE $(date -Is)"
