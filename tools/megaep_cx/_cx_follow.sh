#!/bin/bash
# Read-only: wait (up to MAXS s) for the next milestone line in log $1 after line FROM (default: the current end), then
# print every line after FROM (at most 120) and the line count to pass as the next FROM.
L=${1:-/data/fizhang-cx/c31wait.log}
MAXS=${MAXS:-1800}
FROM=${FROM:-$(wc -l < "$L")}
M='^--- [a-z0-9_]+: (rc=|idle after)|ABORT|NO_DRIVER|===DONE|===CHAIN|built$|up to date$|^driver up|^no modprobe|^chain rc=|^try [0-9]+|^GIVEUP|===QUIETRUN_DONE'
t0=$(date +%s)
while ! tail -n +$((FROM + 1)) "$L" | grep -qE "$M"; do
  if [ $(($(date +%s) - t0)) -ge "$MAXS" ]; then echo "FOLLOW_TIMEOUT after ${MAXS}s"; break; fi
  sleep 2
done
tail -n +$((FROM + 1)) "$L" | head -n 120
echo "===FOLLOW_END lines=$(wc -l < "$L") $(date -Is)"
