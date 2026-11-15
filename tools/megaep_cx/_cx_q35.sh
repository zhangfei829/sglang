cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S); mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=14400 TRIES=4
export FILES=cx_layer.hip:7527f932,cx_gemm1.hip:99561f96,cx_gemm2.hip:30cfce76,cx_stage2.hip:3b3f02f9,cx_p2p.hip:b649b51b
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,XDEV=0+1+2+3,XNAME=p2p
# Where the 1.39 TB/s a GPU sends (every GPU writing to the other three, run 1114_083143) is capped: masks
# senders:targets, 15:15 all to all, 1:14 GPU 0 to the other three (one GPU sending), 14:1 the other three to GPU 0
# (one GPU receiving), 1:2 one pair, 3:12 and 5:10 two senders to two receivers. Small checked run first.
M=P2PMASKS=15:15+1:14+14:1+1:2+3:12+5:10
export CHAIN_ENV=$X,$M,ROUNDS=1,XTO=180,CX_P2PG=1,CX_P2PLDS=200000,CX_P2PCHK=1,XCMD=bash+/cx/_cx_p2p.sh+16+10
export CHAIN_ENV2=$X,$M,ROUNDS=3,XTO=900,CX_P2PG=1,CX_P2PLDS=200000,XCMD=bash+/cx/_cx_p2p.sh+352+10+0
export CHAIN_ENV3=$X,$M,ROUNDS=2,XTO=900,CX_P2PG=3,XCMD=bash+/cx/_cx_p2p.sh+352+0
bash /data/fizhang-cx/_cx_quietrun.sh
echo "===Q35_DONE $(date -Is)"
