cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:55b9b4e2,cx_gemm1.hip:99561f96,cx_gemm2.hip:7a7882e7,cx_stage2.hip:d0f95983,cx_p2p.hip:db167d86
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p
# remote TDM stores (8 rows, wait each unit / 8 in flight a wave) from 32 / 64 / 128 / all CUs, one WG a CU (LDS
# 200000 B a WG): does the rate a GPU sends grow with the CUs that send (a CU limit) or stop short of all (the link)?
export CHAIN_ENV=$X,ROUNDS=1,XTO=120,CX_P2PG=1,CX_P2PLDS=200000,P2PNS=32,XCMD=bash+/cx/_cx_p2p.sh+16+4
export CHAIN_ENV2=$X,ROUNDS=3,XTO=600,CX_P2PG=1,CX_P2PLDS=200000,P2PNS=32+64+128+0,XCMD=bash+/cx/_cx_p2p.sh+352+4+5
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q27_DONE $(date -Is)"
