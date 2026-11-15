# Read-only: every cx_p2p result line on this node (runs/*/p2p*.log and quietrun logs), with its header line
cd /data/fizhang-cx || exit 1
for f in runs/*/p2p*.log runs/*/*p2p*.log; do
  [ -e "$f" ] || continue
  echo "=== $f $(stat -c %y "$f" | cut -c1-19)"
  grep -E '^CUs |contiguous|128-row units|TDM ' "$f" | grep -v check | head -n 30
done
echo "===P2PFIND_DONE"
