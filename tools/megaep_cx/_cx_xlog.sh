# Read-only: the newest N (default 4) XCMD logs named NAME_r<round>.log under runs/ (default NAME wv), oldest first
cd /data/fizhang-cx/runs || exit 1
N=${2:-4}
for f in $(ls -t */${1:-wv}_r*.log 2>/dev/null | head -n "$N" | tac); do
  echo "=== $f $(stat -c %y "$f" | cut -c1-19)"
  grep -vE '^Function Name|^$' "$f" | head -n 40
done
echo "===XLOG_DONE"
