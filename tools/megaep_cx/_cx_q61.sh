cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
# split forwarder (2 units storing) on 64 and 48 CUs against the forwarder on 64, 3 alternated rounds
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:767dca01
C4=8:CX_PCFG=4@CX_YMODE=3
F=$C4@CX_FWD
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=512+4096+16384,S2POL=$C4+${F}=64+${F}=64@CX_FWDSPLIT=3+${F}=48@CX_FWDSPLIT=3,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q61_DONE $(date -Is)"
