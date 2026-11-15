cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# TDM scatter stores (pattern 5) from 32 CUs: placed by the dispatcher (0) against CU-masked layouts: the forwarder's
# (1), c % 8 == 0 (2), c < 32 (3), c % 64 < 8 (4), c % 32 < 4 (5), then the dispatcher's again
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_p2p.hip:94d5f29a,_cx_p2p.sh:187d7bd0
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=900,CX_P2PG=1,CX_P2PLDS=200000,P2PNS=32,P2PCUMS=0+1+2+3+4+5+0
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2p.sh+1400+5
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q52_DONE $(date -Is)"
