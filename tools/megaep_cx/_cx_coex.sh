#!/bin/bash
# In fizhang-cx under the chain's gate (XCMD, XDEV=0+1+2+3, MAXH=2): GEMM2 on GPU 0 (local y, T CT, pol 8, the
# variants in G2VS, /cx/k/cx_gemm2) alone, and while a second process keeps a writer resident beside it (/cx/kl/cx_p2p,
# one WG a CU on PN CUs, one long launch looping over 352 MB a target):
#   R: TDM stores (pattern 10) into GPUs 1-3        L: the same into GPU 0's own memory
#   P: plain 16-B stores (pattern 3) into own memory  Q: plain 16-B stores (pattern 0) into GPUs 1-3
#   I: GPUs 1-3 write GPU 0 with TDM stores (incoming traffic only; GPU 0's CUs store nothing)
# A short run (16 MB a target) measures the writer's rate first; the loop count then makes a launch last ~WSEC s.
# The GEMM2 variants run back to back while the writer lives; a run counts only if the writer was still running at
# its end. A writer slowing the GEMM2 WG on its CU slows the whole persistent kernel.
set -uo pipefail
ulimit -c 0
cd /cx/k || exit 1
P2=/cx/kl/cx_p2p
test -x $P2 && test -x ./cx_gemm2 || { echo "ABORT: binaries missing"; exit 1; }
md5sum /cx/kl/cx_p2p.built.hip cx_gemm2.built.hip | cut -c1-8
# G2VS entries l0 / l1 / l2: instead of a GEMM2 variant, /cx/kl/cx_ldbw with LDBW_MODE 0 / 1 / 2 (async b128 / TDM a
# wave / TDM wave 0 loads streaming into an LDS ring, one WG a CU), built here from /cx/cx_ldbw.hip when it changed
if [[ "${G2VS:-}" == *l* ]]; then
  cp /cx/cx_ldbw.hip /cx/kl/cx_ldbw.hip && sed -i 's/\x0d//' /cx/kl/cx_ldbw.hip || exit 1
  if [ ! -x /cx/kl/cx_ldbw ] || ! cmp -s /cx/kl/cx_ldbw.hip /cx/kl/cx_ldbw.built.hip; then
    rm -f /cx/kl/cx_ldbw.new
    hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o /cx/kl/cx_ldbw.new /cx/kl/cx_ldbw.hip 2>&1 | grep -v warning | head -n 20
    test -x /cx/kl/cx_ldbw.new || { echo "ABORT: cx_ldbw build failed"; exit 1; }
    mv /cx/kl/cx_ldbw.new /cx/kl/cx_ldbw && cp /cx/kl/cx_ldbw.hip /cx/kl/cx_ldbw.built.hip
    echo "cx_ldbw built"
  fi
  md5sum /cx/kl/cx_ldbw.built.hip | cut -c1-8
fi
T=${CT:-16384}
g2() {
  if [[ $1 == l* ]]; then
    HIP_VISIBLE_DEVICES=0 LDBW_MODE=${1#l} timeout -s KILL 120 /cx/kl/cx_ldbw > /tmp/coex_g2.log 2>&1
    local q=$?
    grep -E "^ldbw|back to back" /tmp/coex_g2.log | cut -c1-120 | sed "s/^/$1 rc $q: /"
    return
  fi
  HIP_VISIBLE_DEVICES=0 timeout -s KILL 120 ./cx_gemm2 $T $1 8 > /tmp/coex_g2.log 2>&1
  local r=$?
  echo "v$1 rc $r: $(grep -E "^T $T persistent" /tmp/coex_g2.log | cut -c1-90)"
}
wr() {  # $1 log, $2 MB a target, $3 pattern, $4 senders mask, $5 targets mask, $6 own memory, $7 loops
  env ${PN:+CX_P2PN=$PN} CX_P2PG=1 CX_P2PREPS=1 CX_P2PLOOP=$7 CX_P2PSEND=$4 CX_P2PTO=$5 CX_P2PSELF=$6 \
    timeout -s KILL 240 $P2 $2 $3 > $1 2>&1
}
bg() {  # $1 tag, $2 pattern, $3 senders mask, $4 targets mask, $5 own memory, $6 targets a sender
  wr /tmp/coex_cal.log 16 $2 $3 $4 $5 1
  local r
  r=$(grep -oE '[0-9.]+ GB/s out' /tmp/coex_cal.log | head -n 1 | cut -d' ' -f1)
  if [ -z "$r" ]; then
    echo "ABORT $1: no rate from the calibration run"
    tail -n 5 /tmp/coex_cal.log
    return
  fi
  local lp
  lp=$(awk -v r="$r" -v k=$6 -v s=${WSEC:-6} 'BEGIN { printf "%d", s * r * 1e9 / (352 * 1048576 * k) + 1 }')
  echo "--- beside $1 ($(date +%T)): calibration $r GB/s, $lp loops"
  wr /tmp/coex_$1.log 352 $2 $3 $4 $5 $lp &
  local pid=$!
  sleep 1
  for v in ${G2VS:-0}; do
    g2 $v
    kill -0 $pid 2>/dev/null && echo "  writer still running: counts" || echo "  writer had ended: void"
  done
  wait $pid
  echo "  writer rc $?: $(grep -E "^(TDM|contig|local)" /tmp/coex_$1.log | cut -c1-120)"
  grep -E "ABORT|HIP error" /tmp/coex_$1.log
}
for rd in $(seq ${CROUNDS:-2}); do
  echo "=== round $rd"
  echo "--- alone"
  for v in ${G2VS:-0}; do g2 $v; done
  for m in ${MODES:-R L I}; do
    case $m in
      R) bg R 10 1 14 0 3 ;;
      L) bg L 10 1 14 1 1 ;;
      P) bg P 3 1 14 0 3 ;;
      Q) bg Q 0 1 14 0 3 ;;
      I) bg I 10 14 1 0 1 ;;
    esac
  done
done
echo "===COEX_DONE"
