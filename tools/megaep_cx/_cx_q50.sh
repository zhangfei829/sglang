cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:85d25349,cx_gemm1.hip:99561f96,cx_gemm2.hip:c4b13a16,cx_stage2.hip:23467846
# 16K, the forwarder on 32 CUs, timing its waves: 16 waves 5 buffers (512 B rows), 4 buffers at 512 / 528 B rows,
# 8 waves 4 buffers 528 B rows, and the probes without TDM stores (1) or without Y loads (2)
F=8:CX_PCFG=4@CX_YMODE=3@CX_FWDTS=1@CX_FWD=32
export CHAIN_ENV=SKIP_G1=1,SKIP_G2=1,WAIT=900,S2T=16384,S2POL=$F+$F@CX_FWDD=4+$F@CX_FWDD=4@CX_FWDP=528+$F@CX_FWDW=8@CX_FWDD=4@CX_FWDP=528+$F@CX_FWDPROBE=1@CX_SEQPROBE=1+$F@CX_FWDPROBE=2@CX_SEQPROBE=1,ROUNDS=1
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q50_DONE $(date -Is)"
