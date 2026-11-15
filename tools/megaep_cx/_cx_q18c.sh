#!/bin/bash
# C3-1 host, a quiet-window queue (_cx_quietrun.sh), run in the foreground (logind ends a session's background
# processes on this node): cx_p2p's TDM scatter-store patterns against plain stores
#   job 1: first run of the TDM patterns, small: 4 MB to each peer, patterns 4 and 5
#   job 2: 352 MB to each peer (a 16K stage 2's return per GPU is ~1.06 GB), patterns 3 0 1 4 5
#   job 3: 64 MB to each peer, patterns 0 1 4 5
cd /data/fizhang-cx || exit 1
old=quietrun_old/$(date +%m%d_%H%M%S)
mkdir -p "$old"
for f in quietrun_*.log; do [ -e "$f" ] && mv "$f" "$old/"; done
export QUIET=30 MAXW=1800 TRIES=4
export FILES=cx_p2p.hip:e6c4ea1c
X=LAYER_ONLY=1,SKIP_G1=1,SKIP_G2=1,SKIP_S2=1,ROUNDS=1,XDEV=0+1+2+3,XTO=120,XNAME=p2p
export CHAIN_ENV=$X,XCMD=bash+/cx/_cx_p2p.sh+4+4+5
export CHAIN_ENV2=$X,XCMD=bash+/cx/_cx_p2p.sh+352+3+0+1+4+5
export CHAIN_ENV3=$X,XCMD=bash+/cx/_cx_p2p.sh+64+0+1+4+5
bash /data/fizhang-cx/_cx_quietrun.sh
for j in 1 2 3; do
  echo "=== job $j"
  grep -hE '^(CUs|contiguous|128-row|local|TDM|UALink|ABORT|HIP error)' quietrun_${j}_1.log 2>/dev/null
done
echo "===Q18C_DONE $(date -Is)"
