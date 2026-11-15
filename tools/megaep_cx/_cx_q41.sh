cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9,cx_p2p.hip:bf46a4d3,cx_ldbw.hip:28aef257
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3
# run 1114_092442: a TDM writer on a CU (remote or own memory) slows GEMM2's async loads there ~1.8x, plain local
# stores do not. Are TDM loads slowed too? cx_ldbw (one WG a CU, HBM stream and L2-hit stream) beside the writers.
export CHAIN_ENV=$X,XNAME=coexld,MAXH=2,ROUNDS=1,XTO=900,PN=8,WSEC=6,G2VS=l0+l1+l2+2,MODES=L+R+P,CROUNDS=2,XCMD=bash+/cx/_cx_coex.sh
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q41_DONE $(date -Is)"
