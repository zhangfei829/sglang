#!/bin/bash
# _cx_p2p.sh once for each WGs-a-CU setting in P2PGS (entries G:LDS, CX_P2PG and CX_P2PLDS; default 1:200000, one WG
# a CU), passing this script's arguments through
rc=0
for g in ${P2PGS:-1:200000}; do
  CX_P2PG=${g%%:*} CX_P2PLDS=${g#*:} bash /cx/_cx_p2p.sh "$@" || rc=$?
done
exit $rc
