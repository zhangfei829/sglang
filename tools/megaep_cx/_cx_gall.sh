# usage: bash _cx_gall.sh PATTERN [N]: the last N (default 40) lines matching PATTERN in every old and current
# quietrun log, each prefixed by its run directory
cd /data/fizhang-cx || exit 1
for f in quietrun_old/*/quietrun_*.log quietrun_*.log; do
  [ -e "$f" ] || continue
  grep -E "$1" "$f" | sed "s|^|$(dirname "$f" | sed 's|quietrun_old/||'): |"
done | tail -n "${2:-40}"
echo "===GALL_DONE"
