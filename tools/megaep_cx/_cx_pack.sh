#!/bin/bash
# C1 host: pack /data/fizhang-cx (sources, scripts, reference copies, the AITER bench copy; no run logs) into
# /data/fz_pack.tgz for another node, and print its md5
set -uo pipefail
cd /data || exit 1
rm -f /data/fz_pack.tgz
tar czf /data/fz_pack.tgz --exclude=fizhang-cx/runs --exclude=fizhang-cx/quietrun_old --exclude='fizhang-cx/quietrun_q*' \
  --exclude='fizhang-cx/*.log' fizhang-cx || { echo "ABORT: tar failed"; exit 1; }
ls -la /data/fz_pack.tgz
md5sum /data/fz_pack.tgz
echo "===PACK_DONE"
