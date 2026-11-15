cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
hb=$(md5sum /data/fizhang-cx/kg84/cx_gemm1.hip | cut -c1-8)
[ "$hb" = 702d2934 ] || { echo "ABORT: kg84/cx_gemm1.hip md5 $hb"; echo "===Q84_DONE $(date -Is)"; exit 1; }
h1=$(git hash-object --no-filters next2/cx_gemm1.hip)
hl=$(git hash-object --no-filters next2/cx_layer.hip)
[ "${h1:0:8}" = 1ab8791d ] || { echo "ABORT: next2/cx_gemm1.hip is $h1"; echo "===Q84_DONE $(date -Is)"; exit 1; }
[ "${hl:0:8}" = be534b36 ] || { echo "ABORT: next2/cx_layer.hip is $hl"; echo "===Q84_DONE $(date -Is)"; exit 1; }
cp next2/cx_gemm1.hip cx_gemm1.hip
cp next2/cx_layer.hip cx_layer.hip
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:be534b36,cx_gemm1.hip:1ab8791d,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
#   job 1: the standalone GEMM1 (/cx/kg84, source md5 702d2934) at 16K on GPU 0, 3 rounds alternated: 77, 83 (no loads)
#   and where 77's load time goes: 84 every stage loads the same 64 KB (L2-resident), 85 every tile streams expert 0's
#   weights and token tile 0, 86 no load waits, 87 A and B loads 4 B each (the same instructions and waits, a quarter of
#   the bytes), 88 only A's 4 B; 83-88 are probes (wrong results)
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,G1BIN=/cx/kg84/cx_gemm1,G1VS=77+83+84+85+86+87+88,G1TT=16384,ROUNDS=3,WAIT=900,CELLTRY=3
#   job 2: the layer's new default (g1fourp from 8192 tokens; the device code identical to q82's) at 16K and 4K, one
#   round, CX_G1PSHOW=1 prints g1fourp's grid where it is used
export CHAIN_ENV2=$L,LPOL=0:CX_G1PSHOW=1,LT=16384+4096,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q84_DONE $(date -Is)"
