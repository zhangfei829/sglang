#!/bin/bash
# In fizhang-cx, no GPU use: for every g2p kernel in both assembly files A and B, compare the instruction streams
# (comments, which name blocks by the function's number, cut; block labels renumbered; blank lines dropped).
# Refuses on a body under 100 lines. SHOW=<kernel> prints the first NSHOW lines of that kernel's diff instead.
set -uo pipefail
A=${A:-/cx/k/cx_gemm2.s}
B=${B:-/cx/knext/cx_gemm2.s}
for f in "$A" "$B"; do test -s "$f" || { echo "ABORT: $f missing"; exit 1; }; done
md5sum "$(dirname "$A")/cx_gemm2_isa.hip" "$(dirname "$B")/cx_gemm2_isa.hip"
body() {
  awk -v F="$2" '$0 ~ "^" F ":" { on = 1; next } on && /^\.Lfunc_end/ { exit } on' "$1" |
    sed -E 's/[[:space:]]*;.*$//; s/\.LBB[0-9]+_/.LBB_/g; /^[[:space:]]*$/d'
}
if [ -n "${SHOW:-}" ]; then
  diff <(body "$A" "$SHOW") <(body "$B" "$SHOW") | head -n "${NSHOW:-60}"
  echo ===DONE
  exit 0
fi
names=$(grep -oE '^_ZN2cx3g2pI[A-Za-z0-9_]+:' "$A" | tr -d ':' | sort -u)
nk=0
nd=0
for n in $names; do
  grep -q "^$n:" "$B" || continue
  lx=$(body "$A" "$n" | wc -l)
  ly=$(body "$B" "$n" | wc -l)
  [ "$lx" -gt 100 ] && [ "$ly" -gt 100 ] || { echo "ABORT: $n bodies $lx / $ly lines"; exit 1; }
  x=$(body "$A" "$n" | md5sum | cut -c1-12)
  y=$(body "$B" "$n" | md5sum | cut -c1-12)
  nk=$((nk + 1))
  if [ "$x" = "$y" ]; then
    echo "IDENTICAL $lx $n"
  else
    nd=$((nd + 1))
    echo "DIFFERENT $lx/$ly $n"
  fi
done
echo "compared $nk, different $nd"
echo ===DONE
