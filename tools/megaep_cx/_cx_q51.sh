cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# TDM scatter stores from 32 CUs: each WG to one peer (pattern 5) against the peers in turn unit by unit (pattern 12)
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_p2p.hip:8cec427b,_cx_p2p.sh:a31e7b8f
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=600,CX_P2PG=1,CX_P2PLDS=200000,P2PNS=32,P2PINFS=6
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2p.sh+1400+5+12+5+12
bash /data/fizhang-cx/_cx_quietrun.sh
# 16K, the forwarder on 32 CUs alone once GEMM2 is done, against beside GEMM2
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:e2ca0a20
F=8:CX_PCFG=4@CX_YMODE=3@CX_FWDTS=1@CX_FWD=32
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=16384,S2POL=$F@CX_FWDSEQ=1+$F,ROUNDS=2
unset CHAIN_ENV2
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q51_DONE $(date -Is)"
