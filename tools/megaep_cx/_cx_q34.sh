cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9
S=SKIP_G1=1,SKIP_G2=1,WAIT=900
# GEMM2 + send with each destination's rows contiguous (CX_S2SEQ, wrong results; CX_SEQPROBE only marks the arm a
# probe so the chain skips its checks) against the slot layout, both with the staggered TDM y stores (CX_KST):
# cx_p2p sent 128-row units 22% faster into consecutive rows than into scattered ones (run 1114_083143)
export CHAIN_ENV=$S,S2T=16384+4096+1024,S2POL=8:CX_KST=1+8:CX_KST=1@CX_S2SEQ=1@CX_SEQPROBE=1,ROUNDS=3
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q34_DONE $(date -Is)"
