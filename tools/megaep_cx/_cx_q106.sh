cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# does pulling add to the push cap? every GPU pushes to its peers (waves 0-3) and pulls from them (waves 4-7) at once
# (20), against the stores alone (16), the remote loads alone (21) and stores with local loads (13);
# 64 MB first (new device code), then 1400 MB
export FILES=cx_layer.hip:cd9decf8,cx_gemm1.hip:1ab8791d,cx_p2p.hip:7b3f2d1b,_cx_p2p.sh:187d7bd0,_cx_p2pg.sh:b8ec04e3
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=900,P2PGS=1:200000
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2pg.sh+64+16+21+20
export CHAIN_ENV2=$X,XCMD=bash+/cx/_cx_p2pg.sh+1400+16+21+20+13+16+21+20
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q106_DONE $(date -Is)"
