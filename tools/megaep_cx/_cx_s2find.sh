# Read-only: every stage-2 result line at T (default 16384) on this node, one per run and arm, with the run's stage2
# hash; S2PAT filters the arm name (grep -E, default all)
cd /data/fizhang-cx/runs || exit 1
T=${T:-16384}
for d in */; do
  d=${d%/}
  for f in "$d"/s2_${T}_*.log; do
    [ -e "$f" ] || continue
    a=$(basename "$f" .log)
    echo "$a" | grep -q -E "${S2PAT:-.}" || continue
    l=$(grep -h -E "^T $T pol" "$f" | head -n 1)
    [ -n "$l" ] && echo "$d $a: ${l#*: }"
  done
done
echo "===S2FIND_DONE"
