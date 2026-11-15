cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:bdb4b4dd
# the forwarder loading a wave's rows of a unit with one TDM load (CX_FWDTL=1): T 512 alone first, then 4K, 16K;
# c4 push, the forwarder on 32 CUs with async loads, and with TDM loads on 32 / 48 / 64 CUs, timing its waves
C4=8:CX_PCFG=4@CX_YMODE=3
F=$C4@CX_FWDTS=1@CX_FWD
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=512+4096+16384,S2POL=$C4+${F}=32+${F}=32@CX_FWDTL=1+${F}=48@CX_FWDTL=1+${F}=64@CX_FWDTL=1,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q56_DONE $(date -Is)"
