#!/bin/bash
# C3-1 host, no GPU, no container: back up the delivered cx_layer.hip / cx_gemm1.hip (only if they still have the
# delivered hashes), strip CR from the CX_XTM versions uploaded to /data/fizhang-cx/stage10/, put them in place and
# print their hashes for the queue's FILES. Ends with ===PREP10_DONE.
set -u
D=/data/fizhang-cx
S=$D/stage10
cd "$D" || exit 1
for f in cx_layer.hip cx_gemm1.hip; do
  test -s "$S/$f" || { echo "ABORT: $S/$f missing or empty"; echo "===PREP10_DONE"; exit 1; }
done
hl=$(git hash-object --no-filters cx_layer.hip | cut -c1-8)
hg=$(git hash-object --no-filters cx_gemm1.hip | cut -c1-8)
echo "node now: cx_layer.hip $hl, cx_gemm1.hip $hg"
if [ "$hl" = 73ebe51d ] && [ ! -e cx_layer.hip.73ebe51d ]; then cp -p cx_layer.hip cx_layer.hip.73ebe51d; fi
if [ "$hg" = 939e8a1f ] && [ ! -e cx_gemm1.hip.939e8a1f ]; then cp -p cx_gemm1.hip cx_gemm1.hip.939e8a1f; fi
ls -la cx_layer.hip.73ebe51d cx_gemm1.hip.939e8a1f 2>&1
for f in cx_layer.hip cx_gemm1.hip; do
  sed -i 's/\x0d//' "$S/$f"
  grep -c $'\r' "$S/$f"
done
grep -c 'CX_XTM' "$S/cx_layer.hip"
grep -c 'xpb' "$S/cx_gemm1.hip"
cp "$S/cx_layer.hip" cx_layer.hip
cp "$S/cx_gemm1.hip" cx_gemm1.hip
echo "new: cx_layer.hip $(git hash-object --no-filters cx_layer.hip | cut -c1-8) $(wc -l < cx_layer.hip) lines"
echo "new: cx_gemm1.hip $(git hash-object --no-filters cx_gemm1.hip | cut -c1-8) $(wc -l < cx_gemm1.hip) lines"
echo "cx_gemm2.hip $(git hash-object --no-filters cx_gemm2.hip | cut -c1-8), cx_stage2.hip $(git hash-object --no-filters cx_stage2.hip | cut -c1-8)"
echo "===PREP10_DONE $(date -Is)"
