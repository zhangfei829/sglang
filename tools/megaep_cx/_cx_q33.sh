cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9,cx_p2p.hip:c72698b7
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p
# one TDM 2D tile store a wave (16 rows) or a WG (128 rows) per unit against two 8-row scatter stores a wave, the
# rows of a unit consecutive: does a unit drain faster when it takes fewer TDM ops? First a small checked run.
export CHAIN_ENV=$X,ROUNDS=1,XTO=120,CX_P2PG=1,CX_P2PLDS=200000,CX_P2PCHK=1,P2PNS=32+0,XCMD=bash+/cx/_cx_p2p.sh+16+8+9+10
export CHAIN_ENV2=$X,ROUNDS=3,XTO=600,CX_P2PG=1,CX_P2PLDS=200000,P2PNS=32+0,XCMD=bash+/cx/_cx_p2p.sh+352+4+10+8+9
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q33_DONE $(date -Is)"
