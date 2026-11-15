cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_p2p.hip:e182344a,_cx_p2p.sh:a31e7b8f
# TDM scatter stores of 8 rows from 32 / 64 CUs, every GPU writing the other three: rows at random over the region
# (pattern 5, as the combine's receive slots) against consecutive rows (pattern 11), regions of 1400 MB (16K's
# receive buffer) and 64 MB
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=600,CX_P2PG=1,CX_P2PLDS=200000,P2PNS=32+64,P2PINFS=6
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2p.sh+1400+5+11
export CHAIN_ENV2=$X,XCMD=bash+/cx/_cx_p2p.sh+64+5+11
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q49_DONE $(date -Is)"
