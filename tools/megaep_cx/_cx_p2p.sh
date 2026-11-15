#!/bin/bash
# In fizhang-cx, under the chain's gate (XCMD, XDEV=0,1,2,3): build /cx/kl/cx_p2p from /cx/cx_p2p.hip when it changed,
# then run it with this script's arguments (MB_PER_PEER [patterns...]), once for each CU count in P2PNS (0 = all),
# each senders:targets mask pair in P2PMASKS (default 15:15, every GPU writing to the other three), each pattern 11
# in-flight depth in P2PINFS (default 0) and each CU layout in P2PCUMS (CX_P2PMASK, default 0: no CU mask).
set -uo pipefail
ulimit -c 0
mkdir -p /cx/kl && cd /cx/kl || exit 1
cp /cx/cx_p2p.hip . && sed -i 's/\x0d//' cx_p2p.hip || exit 1
md5sum cx_p2p.hip
if [ ! -x cx_p2p ] || ! cmp -s cx_p2p.hip cx_p2p.built.hip; then
  rm -f cx_p2p.new
  hipcc -O3 -std=c++17 --offload-arch=gfx1250 -o cx_p2p.new cx_p2p.hip 2>&1 | grep -v warning | head -n 20
  test -x cx_p2p.new || { echo "ABORT: cx_p2p build failed"; exit 1; }
  mv cx_p2p.new cx_p2p && cp cx_p2p.hip cx_p2p.built.hip
  echo "cx_p2p built"
fi
rc=0
for cm in ${P2PCUMS:-0}; do
  for f in ${P2PINFS:-0}; do
    for n in ${P2PNS:-0}; do
      for m in ${P2PMASKS:-15:15}; do
        if [ "$n" = 0 ]; then
          CX_P2PMASK=$cm CX_P2PINF=$f CX_P2PSEND=${m%%:*} CX_P2PTO=${m#*:} ./cx_p2p "$@" || rc=$?
        else
          CX_P2PMASK=$cm CX_P2PINF=$f CX_P2PN=$n CX_P2PSEND=${m%%:*} CX_P2PTO=${m#*:} ./cx_p2p "$@" || rc=$?
        fi
      done
    done
  done
done
exit $rc
