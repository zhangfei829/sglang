cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9,cx_p2p.hip:bf46a4d3
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3
# cx_p2p's plain-store patterns (0, 3) now loop too: small smoke first (CX_P2PCHK checks pattern 10)
export CHAIN_ENV=$X,XNAME=p2p,P2PMASKS=1:14,ROUNDS=1,XTO=180,CX_P2PG=1,CX_P2PLOOP=2,CX_P2PCHK=1,XCMD=bash+/cx/_cx_p2p.sh+16+3+0+10
# which part of GEMM2 a co-resident writer slows (0 full, 1 no epilogue, 2 loads only, 4 no global loads), and
# whether plain stores do it too (run 1114_091845: TDM writers, remote or own memory, 842-851 -> 1380-1440 us)
export CHAIN_ENV2=$X,XNAME=coex,MAXH=2,ROUNDS=1,XTO=900,PN=8,WSEC=6,G2VS=0+1+2+4,MODES=L+P+R+Q,CROUNDS=2,XCMD=bash+/cx/_cx_coex.sh
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q40_DONE $(date -Is)"
