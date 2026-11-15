#!/bin/bash
# C1 host: _cx_then.sh LOG MARKER SCRIPT OUT: wait until LOG has a line starting with MARKER (one queue done), then run
# SCRIPT (the next queue) with its output in OUT
cd /data/fizhang-cx || exit 1
until grep -q "^$2" "$1" 2>/dev/null; do sleep 10; done
bash "$3" > "$4" 2>&1
