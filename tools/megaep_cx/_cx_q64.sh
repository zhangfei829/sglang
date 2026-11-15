cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# remote read bandwidth (pull instead of push): local async (18), remote async (17), remote vector loads (19);
# 64 MB first (new device code), then 1400 MB on all CUs and on the forwarder's 32 / 64 CUs
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_p2p.hip:36738ebf,_cx_p2p.sh:187d7bd0
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=900,P2PGS=1:200000
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2pg.sh+64+18+17+19
export CHAIN_ENV2=$X,XCMD=bash+/cx/_cx_p2pg.sh+1400+18+17+19
export CHAIN_ENV3=$X,P2PNS=32+64,P2PCUMS=1,XCMD=bash+/cx/_cx_p2pg.sh+1400+17+19
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q64_DONE $(date -Is)"
