# Read-only: the standalone GEMM1 variant lines (G1VS cells) of the current quietrun logs, or of quietrun_old/DIR
# usage: bash _cx_g1vq.sh [DIR under quietrun_old]
cd /data/fizhang-cx || exit 1
if [ -n "$1" ]; then P=quietrun_old/$1/quietrun_; else P=quietrun_; fi
for f in "$P"*.log; do
  [ -e "$f" ] || continue
  echo "=== $f"
  grep -E '^g1v|^--- g1v|run dir' "$f" | sort | uniq | head -n 80
  grep -E 'foreign KFD|no foreign' "$f" | tail -n 1
done
echo "===G1VQ_DONE"
