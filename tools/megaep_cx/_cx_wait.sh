#!/bin/bash
# C-rack host: wait (up to MAXS s, default 1800) until the queue log $1 has more than $2 lines that end a try
# (finished / void / FAILED / GIVEUP / QUIETRUN_DONE), then print the queue log's tail and the newest try log's tail.
set -uo pipefail
f=$1; n0=$2; maxs=${MAXS:-1800}; t0=$(date +%s)
cnt() { grep -cE '^try .* (finished|void)|^FAILED|^GIVEUP|QUIETRUN_DONE' "$f" 2>/dev/null || true; }
while [ "$(cnt)" -le "$n0" ]; do
  if [ $(($(date +%s) - t0)) -ge "$maxs" ]; then echo "WAIT: timeout after ${maxs}s"; break; fi
  sleep 2
done
echo "markers: $(cnt), waited $(($(date +%s) - t0)) s"
tail -n "${NQ:-12}" "$f"
n=$(ls -t /data/fizhang-cx/quietrun_*.log 2>/dev/null | head -n 1)
if [ -n "$n" ]; then echo "=== $n"; tail -n "${NT:-40}" "$n"; fi
echo "===WAIT_DONE $(date -Is)"
