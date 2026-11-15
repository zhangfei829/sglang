#!/bin/bash
# C3-1 host, read-only: state of the newest chain run (or run dir $1) without touching it.
# Prints the timing / check / KFD lines of every log so far, whether the chain is still running, and the foreign
# KFD holders seen by the host monitor.
R=${1:-/data/fizhang-cx/runs/$(ls -t /data/fizhang-cx/runs | head -n 1)}
[ -d "$R" ] || R=/data/fizhang-cx/runs/$R
echo "run $R"
echo "now $(date -Is)"
for f in $(ls -tr "$R"/*.log 2>/dev/null); do
  echo "## $(basename "$f" .log) (mtime $(date -r "$f" +%T))"
  grep -E '^T [0-9]+ persistent|^T [0-9]+ layer|check|stress|mismatch|^--- |ABORT|FAIL|error' "$f" | grep -v ': rows ' | head -n 20
done
if sudo -n docker exec fizhang-cx pgrep -af '[_]cx_chain' > /tmp/cx_peek_p.txt 2>&1; then
  echo "chain RUNNING:"
  cat /tmp/cx_peek_p.txt
else
  echo "chain not running"
fi
[ -e /tmp/cx_host.flag ] && echo "host monitor flag present" || echo "host monitor flag absent"
echo "KFD holders now: $(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)"
if [ -s /data/fizhang-cx/foreign.log ]; then
  echo "foreign.log: $(wc -l < /data/fizhang-cx/foreign.log) samples, last:"
  tail -n 3 /data/fizhang-cx/foreign.log
fi
echo "===PEEK_DONE"
