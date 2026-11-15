#!/bin/bash
# In fizhang-cx, no GPU use, after _cx_hostisa.sh: xsxp gained a template parameter (W0). b's xsxp<true> (the old way,
# CX_GXT0=1) renamed to the old xsxp, then every kernel of a compared with b again.
set -uo pipefail
W=/cx/kh
sed -E 's/_Z4xsxpILb1EEv2GX/_Z4xsxp2GX/g' $W/b/cx_layer.s > $W/b/cx_layer_ren.s
grep -o -E '^_Z4xsxp[A-Za-z0-9_]*' $W/a/cx_layer.s
grep -o -E '^_Z4xsxp[A-Za-z0-9_]*' $W/b/cx_layer_ren.s
MINL=5 ALL=0 bash /cx/_cx_isacmp.sh $W/a/cx_layer.s $W/b/cx_layer_ren.s
echo "===XSXISA_DONE"
