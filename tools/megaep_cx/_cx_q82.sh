cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
h1=$(git hash-object --no-filters next2/cx_gemm1.hip)
hl=$(git hash-object --no-filters next2/cx_layer.hip)
[ "${h1:0:8}" = 91f41c01 ] || { echo "ABORT: next2/cx_gemm1.hip is $h1"; echo "===Q82_DONE $(date -Is)"; exit 1; }
[ "${hl:0:8}" = 3db21f4d ] || { echo "ABORT: next2/cx_layer.hip is $hl"; echo "===Q82_DONE $(date -Is)"; exit 1; }
cp next2/cx_gemm1.hip cx_gemm1.hip
cp next2/cx_layer.hip cx_layer.hip
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:3db21f4d,cx_gemm1.hip:91f41c01,cx_gemm2.hip:581e3ca9,cx_stage2.hip:d2a676f9,_cx_chain.sh:e1d0ee23
L=LAYER=1,LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,LTO=600,LPROF=0,GSHOW=/cx/_cx_lyshow.sh,WAIT=900,CELLTRY=3
#   job 1: the new g1fourp (CX_G1PERS=1: the merged GEMM1 with resident WGs) alone at 2K, one cell
export CHAIN_ENV=$L,LPOL=0:CX_G1PERS=1,LT=2048,ROUNDS=1
#   job 2: g1fourp at 512 with the merged GEMM1 forced below g1cut (a combination not run before), one cell
export CHAIN_ENV2=$L,LPOL=0:CX_G1FLAG=0@CX_G1ONE=1@CX_G1PERS=1,LT=512,ROUNDS=1
#   job 3: default against CX_G1PERS=1 at 16K / 8K / 4K / 2K, 3 rounds alternated
export CHAIN_ENV3=$L,LPOL=0+0:CX_G1PERS=1,LT=16384+8192+4096+2048,ROUNDS=3
#   job 4: 1K / 512: default (four GEMM1 kernels forked by flags) against the merged GEMM1 and the merged one with
#   resident WGs, 3 rounds alternated
export CHAIN_ENV4=$L,LPOL=0+0:CX_G1FLAG=0@CX_G1ONE=1+0:CX_G1FLAG=0@CX_G1ONE=1@CX_G1PERS=1,LT=1024+512,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q82_DONE $(date -Is)"
