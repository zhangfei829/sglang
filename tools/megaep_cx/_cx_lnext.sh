#!/bin/bash
# Compile check of cx_layer (no kernel runs): cx_layer.hip and cx_stage2.hip from /cx/next, cx_gemm1.hip and
# cx_gemm2.hip from /cx, built in KD (default /cx/knl). Prints the md5s, errors, the kernels that spill, and the
# combine6s instances with their VGPRs; then the device ISA (-S) for comparing the combine6s bodies.
KD=${KD:-/cx/knl}
mkdir -p "$KD" && cd "$KD" || exit 1
cp /cx/cx_gemm1.hip /cx/cx_gemm2.hip "$KD"/ || exit 1
cp /cx/next/cx_layer.hip /cx/next/cx_stage2.hip "$KD"/ || exit 1
sed -i 's/\x0d//' cx_gemm1.hip cx_gemm2.hip cx_stage2.hip cx_layer.hip
md5sum cx_gemm1.hip cx_gemm2.hip cx_stage2.hip cx_layer.hip
HIPCC="hipcc -O3 -std=c++17 --offload-arch=gfx1250"
$HIPCC -Rpass-analysis=kernel-resource-usage -o cx_layer cx_layer.hip > build_l.log 2>&1
echo "build rc=$?"
grep -m 20 -E 'error' build_l.log
nsc=$(sed 's/.*remark: //' build_l.log | grep -cE '^ *ScratchSize')
nsp=$(sed 's/.*remark: //' build_l.log | grep -E '^ *ScratchSize' | grep -cvE ': 0 \[')
echo "resource lines $nsc, spilling kernels $nsp"
sed 's/.*remark: //' build_l.log | awk '
  /^Function Name:/ { nm = $3; next }
  /^ *VGPRs:/ { vg = $2 }
  /^ *ScratchSize/ { if (nm ~ /combine6s/) printf "%s vgpr %s scratch %s\n", nm, vg, $3 }'
$HIPCC --cuda-device-only -S -o cx_layer.s cx_layer.hip > build_s.log 2>&1
echo "isa rc=$? lines $(wc -l < cx_layer.s)"
# the same four files as the chain's /cx copies, ISA only, then each combine6s<U> body against the new combine6s<U, false>
OD=${OD:-/cx/klold}
mkdir -p "$OD" || exit 1
for f in cx_gemm1 cx_gemm2 cx_stage2 cx_layer; do cp /cx/$f.hip "$OD"/ || exit 1; done
sed -i 's/\x0d//' "$OD"/cx_gemm1.hip "$OD"/cx_gemm2.hip "$OD"/cx_stage2.hip "$OD"/cx_layer.hip
(cd "$OD" && md5sum cx_stage2.hip cx_layer.hip && $HIPCC --cuda-device-only -S -o cx_layer.s cx_layer.hip > build_s.log 2>&1)
echo "old isa rc=$? lines $(wc -l < "$OD"/cx_layer.s)"
body() {
  awk -v n="$2" 'index($0, n":") == 1 {p = 1; next} p && /^\.Lfunc_end/ {exit} p {print}' "$1" |
    sed -E 's/[[:space:]]*;.*$//; s/\.LBB[0-9]+_/.LBB_/g; /^[[:space:]]*$/d'
}
for u in 1 2 4; do
  a=$(grep -m1 -oE "^_Z9combine6sILi${u}EEv[A-Za-z0-9_]*:" "$OD"/cx_layer.s | tr -d :)
  b=$(grep -m1 -oE "^_Z9combine6sILi${u}ELb0EEv[A-Za-z0-9_]*:" "$KD"/cx_layer.s | tr -d :)
  body "$OD"/cx_layer.s "$a" > "$KD"/cmb_old$u.s
  body "$KD"/cx_layer.s "$b" > "$KD"/cmb_new$u.s
  la=$(wc -l < "$KD"/cmb_old$u.s)
  lb=$(wc -l < "$KD"/cmb_new$u.s)
  if [ "$la" -lt 50 ] || [ "$lb" -lt 50 ]; then
    echo "ABORT: combine6s<$u> bodies $la / $lb lines ($a / $b)"
    continue
  fi
  if cmp -s "$KD"/cmb_old$u.s "$KD"/cmb_new$u.s; then
    echo "combine6s<$u>: IDENTICAL ($la lines)"
  else
    echo "combine6s<$u>: DIFFERENT ($la vs $lb lines)"
    diff "$KD"/cmb_old$u.s "$KD"/cmb_new$u.s | head -n 20
  fi
done
echo "===LNEXT_DONE $(date -Is)"
