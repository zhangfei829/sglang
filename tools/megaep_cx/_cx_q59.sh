cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# does a wave's remote TDM store hold back async loads of other waves of its CU, or only its own? On the forwarder's
# 32 / 64 CUs, one WG a CU: stores only (16), loads only (15), stores and loads in different waves (13), in the same
# waves (14), and pattern 5 for reference
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_p2p.hip:597a2712,_cx_p2p.sh:187d7bd0
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=900,P2PGS=1:200000,P2PNS=32+64,P2PCUMS=1
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2pg.sh+1400+16+15+13+14+5
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q59_DONE $(date -Is)"
