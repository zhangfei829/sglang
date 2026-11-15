#!/bin/bash
# In fizhang-cx, no GPU use, after _cx_hostisa.sh: qdispg gained a third template parameter (TDS), so its old
# instances changed names. b's qdispg<X, Y, false> renamed back to the old qdispg<X, Y>, then every kernel of a
# compared with b again; the TDM instance stays b's only extra kernel.
set -uo pipefail
W=/cx/kh
sed -E 's/_Z6qdispgILb([01])ELb([01])ELb0EE/_Z6qdispgILb\1ELb\2EE/g' $W/b/cx_layer.s > $W/b/cx_layer_ren.s
grep -c -E '^_Z6qdispgILb[01]ELb[01]EE' $W/a/cx_layer.s
grep -c -E '^_Z6qdispgILb[01]ELb[01]EE' $W/b/cx_layer_ren.s
grep -o -E '^_Z6qdispg[A-Za-z0-9_]*' $W/b/cx_layer_ren.s
MINL=5 ALL=0 bash /cx/_cx_isacmp.sh $W/a/cx_layer.s $W/b/cx_layer_ren.s
echo "===QDISA_DONE"
