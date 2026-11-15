#!/bin/bash
# In fizhang-cx, compile only (no GPU, no kernel launch): device code objects of cx_layer.hip (which includes
# cx_stage2.hip, cx_gemm2.hip, cx_gemm1.hip) and of cx_stage2.hip, built from the sources of the last layer build
# (/cx/kl) and from the uploaded ones (/cx). Every kernel of an old object is then compared, instruction by
# instruction, with the same kernel of the new object. Ends with ===ISAFLAT_DONE.
set -uo pipefail
ulimit -c 0
W=/cx/isaflat
OBJD=/opt/rocm/llvm/bin/llvm-objdump
BUN=/opt/rocm/llvm/bin/clang-offload-bundler
done_() { echo "===ISAFLAT_DONE $(date -Is)"; exit "$1"; }
test -x $OBJD || { echo "ABORT: no $OBJD"; done_ 1; }
test -x $BUN || { echo "ABORT: no $BUN"; done_ 1; }
rm -rf $W
mkdir -p $W/old $W/new || done_ 1
for f in cx_gemm1 cx_gemm2 cx_stage2 cx_layer; do
  cp /cx/kl/$f.hip $W/old/$f.hip || done_ 1
  cp /cx/$f.hip $W/new/$f.hip || done_ 1
  sed -i 's/\x0d//' $W/old/$f.hip $W/new/$f.hip
done
for s in old new; do (cd $W/$s && md5sum cx_gemm1.hip cx_gemm2.hip cx_stage2.hip cx_layer.hip | sed "s/^/$s /"); done
HC="hipcc --genco -O3 -std=c++17 --offload-arch=gfx1250 -Rpass-analysis=kernel-resource-usage"
t0=$(date +%s)
for s in old new; do
  for m in cx_layer cx_stage2; do
    (cd $W/$s && $HC $m.hip -o $m.hsaco > $m.build.log 2>&1; echo "$s $m rc=$?" > $m.rc) &
  done
done
wait
echo "builds took $(( $(date +%s) - t0 )) s"
cat $W/old/*.rc $W/new/*.rc
for s in old new; do
  for m in cx_layer cx_stage2; do
    grep -q 'rc=0' $W/$s/$m.rc || { grep -m 20 error $W/$s/$m.build.log; echo "ABORT: $s $m build"; done_ 1; }
    echo "$s $m.hsaco: $(stat -c %s $W/$s/$m.hsaco) B, starts $(head -c 24 $W/$s/$m.hsaco | tr -c '[:print:]' '.')"
    tg=$($BUN --list --type=o --input=$W/$s/$m.hsaco 2>/dev/null | grep gfx1250 | head -n 1)
    if [ -n "$tg" ]; then
      $BUN --unbundle --type=o --input=$W/$s/$m.hsaco --targets="$tg" --output=$W/$s/$m.co ||
        { echo "ABORT: unbundle $s $m ($tg)"; done_ 1; }
      echo "$s $m: unbundled $tg, $(stat -c %s $W/$s/$m.co) B"
    else
      cp $W/$s/$m.hsaco $W/$s/$m.co
    fi
    $OBJD -d --no-show-raw-insn $W/$s/$m.co > $W/$s/$m.s
    mkdir -p $W/$s/$m.fn
    awk -v dir=$W/$s/$m.fn '
      /^[0-9a-f]+ <.*>:$/ { if (f != "") close(f); n = $2; gsub(/[<>:]/, "", n); f = dir "/" n; next }
      f != "" { l = $0; sub(/[ \t]*\/\/.*$/, "", l); gsub(/<[^>]*>/, "", l); if (l ~ /[^ \t]/) print l > f }' $W/$s/$m.s
    nl=$(wc -l < $W/$s/$m.s)
    nf=$(ls $W/$s/$m.fn | wc -l)
    echo "$s $m: $nl lines, $nf functions"
    [ "$nl" -gt 1000 ] && [ "$nf" -gt 5 ] || { echo "ABORT: $s $m disassembly too small"; done_ 1; }
  done
done
for m in cx_layer cx_stage2; do
  same=0
  ndiff=0
  miss=0
  for f in $W/old/$m.fn/*; do
    n=${f##*/}
    g=$W/new/$m.fn/$n
    if [ ! -f "$g" ]; then
      miss=$((miss + 1))
      echo "MISSING in new: $n"
    elif cmp -s "$f" "$g"; then
      same=$((same + 1))
    else
      ndiff=$((ndiff + 1))
      echo "DIFFERENT: $n ($(wc -l < "$f") vs $(wc -l < "$g") lines)"
      diff "$f" "$g" | head -n 12
    fi
  done
  echo "$m: $same identical, $ndiff different, $miss missing; old $(ls $W/old/$m.fn | wc -l), new $(ls $W/new/$m.fn | wc -l) functions"
  for n in $(ls $W/new/$m.fn); do [ -f "$W/old/$m.fn/$n" ] || echo "$m new kernel: $n ($(wc -l < "$W/new/$m.fn/$n") lines)"; done
done
# resources of the TDM-y push kernels: default (P 1114112 = 65536 | 1048576), kst (269549568 = that | 268435456) and kst
# with split waves (806420480 = that | 536870912)
for s in old new; do
  for m in cx_layer cx_stage2; do
    sed 's/.*remark: //' $W/$s/$m.build.log | awk -v tag="$s $m" '
      /^Function Name:/ { f = $3 }
      /^ *VGPRs:/ { v = $2 }
      /^ *ScratchSize/ { if (f ~ /Lx(1114112|269549568|806420480)E/) print tag, f, "vgpr=" v, "scratch=" $(NF - 1) }'
  done
done
nsp=$(sed 's/.*remark: //' $W/new/cx_layer.build.log $W/new/cx_stage2.build.log | grep -E '^ *ScratchSize' | grep -cvE ': 0 \[')
echo "new kernels with scratch: $nsp"
done_ 0
