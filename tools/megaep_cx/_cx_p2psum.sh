#!/bin/bash
# Read-only: the check and rate lines of the current quietrun try logs (C1 host)
cd /data/fizhang-cx || exit 1
for f in quietrun_1_1.log quietrun_2_1.log; do
  [ -e "$f" ] || continue
  echo "=== $f"
  grep -E -e '^CUs ' -e 'check:' -e 'GB/s out' -e 'ABORT' -e 'run dir' "$f" | sed -e 's/LDS a WG >= [0-9]* B, //' -e 's/ launches back to back//' | head -n 80
done
echo "===P2PSUM_DONE"
