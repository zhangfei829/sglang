cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:a54f3eb7
# the forwarder with its dst entries in LDS (no s_wait_loadcnt 0 ahead of each send): T 512 alone first, then 4K,
# 16K; c4 push against the forwarder on 32 / 48 / 64 CUs and on 32 CUs with 8 waves, timing the forwarder's waves
C4=8:CX_PCFG=4@CX_YMODE=3
F=$C4@CX_FWDTS=1@CX_FWD
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=512+4096+16384,S2POL=$C4+${F}=32+${F}=48+${F}=64+${F}=32@CX_FWDW=8,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q53_DONE $(date -Is)"
