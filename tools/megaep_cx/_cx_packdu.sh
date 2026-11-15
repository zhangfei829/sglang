#!/bin/bash
# C1 host, read-only: sizes of /data/fizhang-cx's entries, to choose what to carry to another node
cd /data/fizhang-cx || exit 1
du -sh --apparent-size -- * 2>/dev/null | sort -h | tail -n 25
echo "files at top level: $(find . -maxdepth 1 -type f | wc -l), of them .log: $(find . -maxdepth 1 -type f -name '*.log' | wc -l)"
du -sh --apparent-size --exclude=runs --exclude=quietrun_old --exclude='*.log' . 2>/dev/null
ls aiter_run 2>&1 | head -n 12
echo "===PACKDU_DONE"
