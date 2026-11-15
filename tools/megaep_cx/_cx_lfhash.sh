#!/bin/bash
# Read-only: for each file under /data/fizhang-cx, its git blob hash as stored (bytes as they are) and with the
# carriage returns removed (what a commit from a core.autocrlf checkout stores), and how many lines end in CR
cd /data/fizhang-cx || exit 1
for f in "$@"; do
  raw=$(git hash-object --no-filters "$f" | cut -c1-8)
  lf=$(tr -d '\r' < "$f" | git hash-object --stdin | cut -c1-8)
  cr=$(grep -c $'\r$' "$f")
  echo "$f: as stored $raw, LF $lf, lines ending in CR $cr"
done
echo "===LFHASH_DONE"
