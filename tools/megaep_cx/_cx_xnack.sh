#!/bin/bash
# read-only: every amdgpu module parameter on this host, and the driver version; launches no kernel
uname -r
cat /sys/module/amdgpu/version 2>/dev/null
modinfo -F version amdgpu 2>/dev/null
modinfo -F filename amdgpu 2>/dev/null
cd /sys/module/amdgpu/parameters || exit 1
for p in *; do
  v=$(cat $p 2>/dev/null | head -c 120)
  echo "$p=$v"
done
echo "===XNACK_DONE"
