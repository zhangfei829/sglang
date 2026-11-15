cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:9de23b7a,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b5d458,cx_stage2.hip:6a877314,cx_p2p.hip:970e4488
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,XDEV=0+1+2+3,XNAME=p2p
# how y leaves GEMM2: TDM tile (default), whole rows from a 2-deep staging (CX_YMODE=0), 256 x 256 tiles with whole
# rows, and 256 x 256 with the remote rows sent during the next unit (CX_YMODE=2)
export CHAIN_ENV=$S,S2T=4096,S2POL=8:CX_YMODE=0+8:CX_PCFG=0@CX_YMODE=0+8:CX_PCFG=0@CX_YMODE=2,ROUNDS=1
export CHAIN_ENV2=$S,S2T=16384+4096,S2POL=8+8:CX_YMODE=0+8:CX_PCFG=0@CX_YMODE=0+8:CX_PCFG=0@CX_YMODE=2,ROUNDS=3
# one WG a CU (as GEMM2): TDM 8 rows waiting each unit, 8 in flight, 32 in flight
export CHAIN_ENV3=$X,XTO=300,CX_P2PG=1,XCMD=bash+/cx/_cx_p2p.sh+352+1+4+5+7
export CHAIN_ENV4=$X,XTO=300,XCMD=bash+/cx/_cx_p2p.sh+352+1+4+5+7
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q23_DONE $(date -Is)"
