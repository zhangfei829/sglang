#!/bin/bash
# No GPU use: kernel $2 of assembly $1 against kernel $4 of assembly $3, instruction streams compared as _cx_isacmp.sh
# does (comments cut, block labels renumbered, blank lines dropped); a body under MINL lines (default 30) aborts
set -uo pipefail
for f in "$1" "$3"; do test -s "$f" || { echo "ABORT: $f missing"; exit 1; }; done
body() {
  awk -v F="$2" 'index($0, F ":") == 1 { on = 1; next } on && /^\.Lfunc_end/ { exit } on' "$1" |
    sed -E 's/[[:space:]]*;.*$//; s/\.LBB[0-9]+_/.LBB_/g; /^[[:space:]]*$/d'
}
lx=$(body "$1" "$2" | wc -l)
ly=$(body "$3" "$4" | wc -l)
if [ "$lx" -lt "${MINL:-30}" ] || [ "$ly" -lt "${MINL:-30}" ]; then
  echo "ABORT: bodies $lx / $ly lines ($2 / $4)"
  exit 1
fi
x=$(body "$1" "$2" | md5sum | cut -c1-12)
y=$(body "$3" "$4" | md5sum | cut -c1-12)
if [ "$x" = "$y" ]; then echo "IDENTICAL $lx: $(basename $1) $2 = $(basename $3) $4"; else echo "DIFFERENT $lx/$ly: $(basename $1) $2 vs $(basename $3) $4"; fi
