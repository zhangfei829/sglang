#!/bin/bash
# No GPU use: every kernel whose name starts with PAT (default _Z) in both assembly files $1 and $2, instruction
# streams compared (comments cut, block labels renumbered, blank lines dropped). A body under MINL lines (default 30)
# aborts. Prints each DIFFERENT kernel and the counts (ALL=1: the IDENTICAL ones too).
set -uo pipefail
A=$1
B=$2
PAT=${PAT:-_Z}
MINL=${MINL:-30}
for f in "$A" "$B"; do test -s "$f" || { echo "ABORT: $f missing"; exit 1; }; done
body() {
  awk -v F="$2" 'index($0, F ":") == 1 { on = 1; next } on && /^\.Lfunc_end/ { exit } on' "$1" |
    sed -E 's/[[:space:]]*;.*$//; s/\.LBB[0-9]+_/.LBB_/g; /^[[:space:]]*$/d'
}
names=$(grep -oE "^${PAT}[A-Za-z0-9_]*:" "$A" | tr -d ':' | sort -u)
nk=0
nd=0
na=0
for n in $names; do
  if ! grep -q "^$n:" "$B"; then
    na=$((na + 1))
    continue
  fi
  lx=$(body "$A" "$n" | wc -l)
  ly=$(body "$B" "$n" | wc -l)
  if [ "$lx" -lt "$MINL" ] || [ "$ly" -lt "$MINL" ]; then
    echo "ABORT: $n bodies $lx / $ly lines"
    exit 1
  fi
  x=$(body "$A" "$n" | md5sum | cut -c1-12)
  y=$(body "$B" "$n" | md5sum | cut -c1-12)
  nk=$((nk + 1))
  if [ "$x" = "$y" ]; then
    [ "${ALL:-0}" = 1 ] && echo "IDENTICAL $lx $n"
  else
    nd=$((nd + 1))
    echo "DIFFERENT $lx/$ly $n"
  fi
done
echo "compared $nk, different $nd, only in $A: $na"
echo "===ISACMP_DONE"
