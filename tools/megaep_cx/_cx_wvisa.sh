#!/bin/bash
# In fizhang-cx (compile only, no GPU): device assembly of /cx/next2/cx_wv.hip, then for every wv kernel the issue
# order of its code, run-length coded: D = LDS read, W = WMMA, w = LDS wait, L = async load, B = barrier, | = label
set -uo pipefail
mkdir -p /cx/kwv && cd /cx/kwv || exit 1
cp /cx/next2/cx_wv.hip wvisa.hip && sed -i 's/\x0d//' wvisa.hip || exit 1
md5sum wvisa.hip
rm -f wvisa.s
hipcc -O3 -std=c++17 --offload-arch=gfx1250 --cuda-device-only -S -o wvisa.s wvisa.hip > wvisa.log 2>&1
test -s wvisa.s || { head -n 20 wvisa.log; echo "ABORT: no assembly"; exit 1; }
[ "$(wc -l < wvisa.s)" -gt 500 ] || { echo "ABORT: assembly too short"; exit 1; }
awk '
function rle(s,   out, i, c, p, n) {
  out = ""; p = ""; n = 0
  for (i = 1; i <= length(s); i++) {
    c = substr(s, i, 1)
    if (c == p) { n++; continue }
    if (p != "") out = out p (n > 1 ? n : "") " "
    p = c; n = 1
  }
  if (p != "") out = out p (n > 1 ? n : "")
  return out
}
/^_Z2wvILi[0-9]+ELi[0-9]+ELi[0-9]+ELi[0-9]+EEvPfPKhiiPx:/ { name = $1; seq = ""; inl = 1; next }
inl && /s_endpgm/ { print name; print "  " rle(seq); inl = 0; next }
inl && /^\.LBB/ { seq = seq "|" }
inl && /ds_load|ds_read/ { seq = seq "D" }
inl && /v_wmma/ { seq = seq "W" }
inl && /s_wait_dscnt/ { seq = seq "w" }
inl && /global_load_async/ { seq = seq "L" }
inl && /s_barrier/ { seq = seq "B" }
' wvisa.s
echo "===WVISA_DONE"
