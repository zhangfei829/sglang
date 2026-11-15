cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# remote stores from the forwarder's CUs (CX_P2PMASK=1) on 32 and 48 CUs: 16-B stores from VGPRs (pattern 1) against
# TDM scatter stores from LDS (pattern 5), with 1 WG a CU (LDS 200000), 3 and 6 WGs a CU
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_p2p.hip:94d5f29a,_cx_p2p.sh:187d7bd0
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=900,P2PGS=1:200000+3:0+6:0,P2PNS=32+48,P2PCUMS=1
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2pg.sh+1400+1+5
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q57_DONE $(date -Is)"
