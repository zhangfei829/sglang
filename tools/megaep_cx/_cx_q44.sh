cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:5c3743d1,cx_stage2.hip:e40d252b,cx_p2p.hip:e182344a,_cx_p2p.sh:a31e7b8f
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=600,CX_P2PG=1,CX_P2PLOOP=2,CX_P2PCHK=1
# TDM remote stores a CU against the stores a wave keeps in flight: GPU 0 alone into GPUs 1-3, 8 / 32 / all CUs,
# pattern 10 (wait for every store after each unit) beside pattern 11 at 0, 2, 6, 14, 30 stores in flight
export CHAIN_ENV=$X,P2PMASKS=1:14,P2PNS=8+32+0,P2PINFS=0+2+6+14+30,XCMD=bash+/cx/_cx_p2p.sh+64+10+11
# the same with every GPU writing to the other three (the link's ceiling)
export CHAIN_ENV2=$X,P2PMASKS=15:15,P2PNS=0+64,P2PINFS=0+6+30,XCMD=bash+/cx/_cx_p2p.sh+64+10+11
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q44_DONE $(date -Is)"
