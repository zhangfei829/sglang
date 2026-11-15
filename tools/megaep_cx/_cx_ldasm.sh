#!/bin/bash
# In fizhang-cx, no GPU use: from /cx/kc2/cx_stage2.s (left by _cx_fwdasm.sh), every instruction of kernel PAT
# (default the split forwarder fwds<4,512,3>) from B lines before its first async load to A lines after it
set -uo pipefail
PAT=${PAT:-_Z4fwdsILi4ELi512ELi3EEv7FwdArgs}
B=${B:-60}
A=${A:-120}
cd /cx/kc2 || exit 1
test -s cx_stage2.s || { echo "ABORT: no cx_stage2.s"; exit 1; }
awk -v P="$PAT" '
  /^_Z[A-Za-z0-9_]*:/ { nm = $1; sub(/:$/, "", nm); on = (nm == P); next }
  on && /^.Lfunc_end/ { on = 0 }
  !on { next }
  { op = $1; if (op == "" || op ~ /^[.;\/]/) next; line = $0; sub(/^[ \t]+/, "", line); sub(/[ \t]*;.*$/, "", line); print line }
' cx_stage2.s > fwds_body.txt
wc -l fwds_body.txt
first=$(grep -n -m1 global_load_async fwds_body.txt | cut -d: -f1)
test -n "$first" || { echo "ABORT: no async load in $PAT"; exit 1; }
lo=$((first > B ? first - B : 1))
sed -n "${lo},$((first + A))p" fwds_body.txt | cat -n
echo "async loads in the kernel: $(grep -c global_load_async fwds_body.txt), s_wait_xcnt: $(grep -c s_wait_xcnt fwds_body.txt)"
echo "===LDASM_DONE"
