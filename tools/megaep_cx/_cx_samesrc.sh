#!/bin/bash
# Read-only: is each copy uploaded to /tmp/chk the same source as /data/fizhang-cx's, carriage returns aside?
# For a different one, the first lines of the diff (< the uploaded copy, > the node's).
for f in "$@"; do
  test -s /tmp/chk/$f || { echo "$f: ABORT, no /tmp/chk/$f"; continue; }
  test -s /data/fizhang-cx/$f || { echo "$f: ABORT, no /data/fizhang-cx/$f"; continue; }
  a=$(tr -d '\r' < /tmp/chk/$f | md5sum | cut -c1-12)
  b=$(tr -d '\r' < /data/fizhang-cx/$f | md5sum | cut -c1-12)
  if [ "$a" = "$b" ]; then
    echo "$f: SAME ($a, $(tr -d '\r' < /tmp/chk/$f | wc -l) lines)"
  else
    echo "$f: DIFFERENT uploaded $a node $b"
    diff <(tr -d '\r' < /tmp/chk/$f) <(tr -d '\r' < /data/fizhang-cx/$f) | head -n 40
  fi
done
echo "===SAMESRC_DONE"
