cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:5c3743d1,cx_stage2.hip:e40d252b,cx_p2p.hip:bf46a4d3
G=SKIP_G1=1,SKIP_S2=1,WAIT=900
# config 4 (256 x 128 of 4 waves at 64 x 128 each, ns3, two WGs a CU, y tile in ring slots 1-2): first alone and small
export CHAIN_ENV=$G,G2T=512,G2POL=8:CX_PCFG=4@CX_YMODE=3,G2V=0,ROUNDS=1
# local y, alternated with today's default (config 2 TDM, one WG a CU)
export CHAIN_ENV2=$G,G2T=16384+4096,G2POL=8:CX_PCFG=2@CX_YMODE=3+8:CX_PCFG=4@CX_YMODE=3,G2V=0,ROUNDS=3
# where config 4's time goes: no epilogue, loads only, no global loads
export CHAIN_ENV3=$G,G2T=16384,G2POL=8:CX_PCFG=4@CX_YMODE=3,G2V=1+2+4,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q42_DONE $(date -Is)"
