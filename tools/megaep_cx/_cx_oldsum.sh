#!/bin/bash
# C1 host: summary lines (the ones after "=== summary") of archived try logs whose lines match PAT, e.g.
# PAT='CXNWG|CXXS' bash _cx_oldsum.sh
cd /data/fizhang-cx || exit 1
for f in $(grep -lE "${PAT:?}" quietrun_old/*/quietrun_*.log quietrun_*.log 2>/dev/null); do
  echo "=== $f"
  awk '/^=== summary/{s=1} s' "$f" | grep -E "${PAT}|^=== summary" | cut -c1-200
done
echo "===OLDSUM_DONE"
