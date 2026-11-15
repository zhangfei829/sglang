cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9,cx_p2p.hip:b8ec38d0
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3
# GEMM2 on GPU 0 beside only 6 (remote) / 8 (own memory) resident writer WGs: q38's full-grid writers kept GEMM2 from
# starting (run 1114_091516). If GEMM2 now runs: a writer that slows the GEMM2 WG on its CU slows the whole persistent
# kernel; remote as fast as own memory says the wait behind remote stores is only the storing WG's.
export CHAIN_ENV=$X,XNAME=coex,MAXH=2,ROUNDS=1,XTO=900,PN=8,LR=600,LL=8000,MODES=R+L,CROUNDS=3,XCMD=bash+/cx/_cx_coex.sh
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q39_DONE $(date -Is)"
