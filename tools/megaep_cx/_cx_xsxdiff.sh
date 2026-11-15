#!/bin/bash
# In fizhang-cx, no GPU use, after _cx_xsxisa.sh: the diff of a's xsxp and b's xsxp<true> (comments and labels cut)
set -uo pipefail
W=/cx/kh
bash /cx/_cx_fnasm.sh $W/a/cx_layer.s _Z4xsxp2GX $W/xa.s > /dev/null
bash /cx/_cx_fnasm.sh $W/b/cx_layer_ren.s _Z4xsxp2GX $W/xb.s > /dev/null
norm() { sed -e 's/;.*//' -e 's/[[:space:]]*$//' -e '/^[[:space:]]*$/d' -e 's/\.LBB[0-9_]*/L/g' "$1"; }
norm $W/xa.s > $W/xa.n
norm $W/xb.s > $W/xb.n
wc -l $W/xa.n $W/xb.n
diff $W/xa.n $W/xb.n
echo "--- s_wait_xcnt in each: $(grep -c s_wait_xcnt $W/xa.n) $(grep -c s_wait_xcnt $W/xb.n)"
echo "===XSXDIFF_DONE"
