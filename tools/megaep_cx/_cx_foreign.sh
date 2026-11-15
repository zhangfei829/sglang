# Read-only: where foreign KFD holders showed up in a moved quietrun log dir (default: newest), and which cells retried
# usage: bash _cx_foreign.sh [DIR under quietrun_old]
cd /data/fizhang-cx/quietrun_old || exit 1
D=${1:-$(ls -t | head -n 1)}
for f in "$D"/quietrun_*.log; do
  echo "=== $f"
  grep -nE 'foreign|retry|CELLTRY|void|discard|holder' "$f" | head -n 40
done
echo "===FOREIGN_DONE"
