cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9,cx_p2p.hip:b8ec38d0
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3
# Is the wait of loads behind remote TDM stores the storing WG's own, or every WG's on that CU? First the new cx_p2p
# paths (looped launch, own-memory target) alone, small and checked; then GEMM2 on GPU 0 beside a resident writer
# (_cx_coex.sh: remote, own memory, incoming only), two holders (MAXH=2: both are this container's processes).
export CHAIN_ENV=$X,XNAME=p2p,P2PMASKS=1:14,ROUNDS=1,XTO=180,CX_P2PG=1,CX_P2PLOOP=2,CX_P2PCHK=1,XCMD=bash+/cx/_cx_p2p.sh+16+10
export CHAIN_ENV2=$X,XNAME=p2pself,P2PMASKS=1:14,ROUNDS=1,XTO=180,CX_P2PG=1,CX_P2PLOOP=2,CX_P2PCHK=1,CX_P2PSELF=1,XCMD=bash+/cx/_cx_p2p.sh+16+10
export CHAIN_ENV3=$X,XNAME=coex,MAXH=2,ROUNDS=1,XTO=900,XCMD=bash+/cx/_cx_coex.sh
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q38_DONE $(date -Is)"
