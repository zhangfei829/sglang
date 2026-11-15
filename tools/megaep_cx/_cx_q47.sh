cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:8a570df3
# 16K and 4K, one round: c4 push against the pipelined forwarder on 32 / 48 / 64 CUs, 8-wave WGs, 3 units ahead
C4=8:CX_PCFG=4@CX_YMODE=3
F=$C4@CX_FWDTS=1@CX_FWD
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=16384+4096,S2POL=$C4+$F=32+$F=32@CX_FWDW=8+$F=48+$F=64+$F=32@CX_FWDF=3,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q47_DONE $(date -Is)"
