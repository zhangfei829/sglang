#!/bin/bash
# In fizhang-cx under the chain's gate (XCMD, XDEV=0+1+2+3, MAXH=2): can 32 CUs forward while 224 compute?
# GEMM2 on GPU 0 (local y, T CT, pol 8, persistent config PCFG with TDM y, /cx/k/cx_gemm2) and a TDM writer
# (/cx/kl/cx_p2p pattern 11, P2PINF stores a wave in flight, GPU 0 into GPUs 1-3, one WG a CU) on disjoint CU sets
# given by HSA_CU_MASK. The writer's 32 CUs are 32k + 8j + k (k = 0..7, j = 0..3): 4 on each XCD whether the mask
# numbers CUs XCD by XCD or round-robin over the XCDs. Each round: GEMM2 on all CUs; GEMM2 on the other 224; the
# writer alone on its 32; then both at once (the writer one long launch of ~WSEC s).
set -uo pipefail
ulimit -c 0
cd /cx/k || exit 1
P2=/cx/kl/cx_p2p
test -x $P2 && test -x ./cx_gemm2 || { echo "ABORT: binaries missing"; exit 1; }
md5sum /cx/kl/cx_p2p.built.hip cx_gemm2.built.hip | cut -c1-8
T=${CT:-16384}
PC=${PCFG:-4}
W=""
G=""
for i in $(seq 0 255); do
  k=$((i / 32)); r=$((i % 32))
  if [ $((r % 8)) -eq $k ]; then W="$W,$i"; else G="$G,$i"; fi
done
W=${W#,}; G=${G#,}
echo "writer CUs $(echo $W | tr ',' ' ' | wc -w), GEMM2 CUs $(echo $G | tr ',' ' ' | wc -w)"
g2() {  # $1 tag, $2 HSA_CU_MASK ("" = all CUs), $3 CX_NWG ("" = default)
  env HIP_VISIBLE_DEVICES=0 CX_PCFG=$PC CX_YMODE=3 ${2:+HSA_CU_MASK=0:$2} ${3:+CX_NWG=$3} \
    timeout -s KILL 120 ./cx_gemm2 $T 0 8 > /tmp/cm_g2.log 2>&1
  local r=$?
  echo "$1 rc $r: $(grep -E "^T $T persistent" /tmp/cm_g2.log | cut -c1-100)"
  grep -E "^persistent:" /tmp/cm_g2.log | cut -c1-110
  grep -E "^check" /tmp/cm_g2.log | cut -c1-80
}
wr() {  # $1 log, $2 MB a target, $3 loops
  env HSA_CU_MASK=0:$W CX_P2PN=32 CX_P2PG=1 CX_P2PREPS=1 CX_P2PLOOP=$3 CX_P2PSEND=1 CX_P2PTO=14 \
    CX_P2PINF=${P2PINF:-6} timeout -s KILL 240 $P2 $2 11 > $1 2>&1
}
for rd in $(seq ${CROUNDS:-3}); do
  echo "=== round $rd ($(date +%T))"
  g2 "GEMM2 all CUs" "" ""
  g2 "GEMM2 224 CUs" "$G" 224
  wr /tmp/cm_cal.log 64 2
  r=$(grep -oE '[0-9.]+ GB/s out' /tmp/cm_cal.log | head -n 1 | cut -d' ' -f1)
  echo "writer alone on its 32 CUs: $r GB/s ($(grep -E '^CUs' /tmp/cm_cal.log | cut -c1-40))"
  if [ -z "$r" ]; then echo "ABORT: no rate from the writer alone"; tail -n 5 /tmp/cm_cal.log; exit 1; fi
  lp=$(awk -v r="$r" -v s=${WSEC:-12} 'BEGIN { printf "%d", s * r * 1e9 / (64 * 1048576 * 3) + 1 }')
  wr /tmp/cm_bg.log 64 $lp &
  pid=$!
  sleep 1
  g2 "GEMM2 224 CUs beside the writer" "$G" 224
  kill -0 $pid 2>/dev/null && echo "  writer still running: counts" || echo "  writer had ended: void"
  wait $pid
  echo "  writer rc $?: $(grep -E 'GB/s out' /tmp/cm_bg.log | cut -c1-110) ($lp loops)"
  grep -E "ABORT|HIP error" /tmp/cm_bg.log /tmp/cm_cal.log
done
echo "===CUMASK_DONE"
