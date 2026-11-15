#!/bin/bash
# In fizhang-cx, no GPU use: register, scratch and occupancy lines of each kernel named in K (space-separated) in
# assembly S, from the comment block the compiler writes after the kernel's body
set -uo pipefail
S=${S:-/cx/kts/b/cx_stage2.s}
test -s "$S" || { echo "ABORT: $S missing"; exit 1; }
for k in ${K:?K}; do
  echo "--- $k"
  awk -v F="$k" 'index($0, F ":") == 1 { on = 1 } on && /^\.Lfunc_end/ { tail = 1 } tail && /NumVgprs|NumAgprs|ScratchSize|Occupancy|NumSgprs|LDSByteSize/ { print; if (++c >= 8) exit }' "$S"
done
echo "===KRES_DONE"
