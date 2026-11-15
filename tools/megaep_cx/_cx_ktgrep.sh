#!/bin/bash
# The "mean of 4" line of every kernel-trace summary under the runs directory (layer: lp_*.kt, stage 2: pf_*.kt),
# oldest run first. PAT narrows the file names (default: all sizes). LY=1: instead the timing line ("T <n> ...") of
# every untraced layer log (ly_*.log).
R=${R:-/data/fizhang-cx/runs}
PAT=${PAT:-}
if [ "${LY:-0}" = 1 ]; then
  for f in $(ls -1 "$R"/*/ly_*"$PAT"*.log 2>/dev/null | sort); do
    run=$(basename "$(dirname "$f")")
    grep -E '^T [0-9]+ ' "$f" | sed "s|^|$run $(basename "$f" .log): |"
  done
  echo "===KTGREP_DONE"
  exit 0
fi
for f in $(ls -1 "$R"/*/lp_*"$PAT"*.kt "$R"/*/pf_*"$PAT"*.kt 2>/dev/null | sort); do
  run=$(basename "$(dirname "$f")")
  line=$(grep -m1 '^mean of 4' "$f")
  [ -n "$line" ] || continue
  echo "$run $(basename "$f" .kt): $line"
done
echo "===KTGREP_DONE"
