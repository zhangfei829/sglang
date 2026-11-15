cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# 1: do other waves' remote TDM stores slow a CU's async loads? loads 6x over (longer than the stores alone): 15, 13, 16
# 2: split forwarder with one TDM load a pair a unit (CX_FWDTL=1) beside GEMM2
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:dd2694a2,cx_p2p.hip:1fc71f7d,_cx_p2p.sh:187d7bd0
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p,ROUNDS=1,XTO=900,P2PGS=1:200000,P2PNS=32,P2PCUMS=1,CX_P2PLOOP=6
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2pg.sh+1400+15+13+16
C4=8:CX_PCFG=4@CX_YMODE=3
F=$C4@CX_FWDTS=1@CX_FWD
export CHAIN_ENV2=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=512+4096+16384,S2POL=${F}=64+${F}=48@CX_FWDSPLIT=3+${F}=48@CX_FWDSPLIT=3@CX_FWDTL=1+${F}=64@CX_FWDSPLIT=3@CX_FWDTL=1,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q63_DONE $(date -Is)"
