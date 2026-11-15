#!/bin/bash
# Inside fizhang-cx: toolchain facts, AITER main (competitor, read and benchmark only) + FlyDSL 0.5.0 side install.
# Touches no GPU (no python imports of torch / aiter / mori: package metadata only).
cd /cx
echo "hipcc: $(which hipcc) | $(hipcc --version 2>&1 | grep -i -m1 'HIP version')"
pip show torch amd-aiter aiter mori flydsl 2>/dev/null | grep -E '^(Name|Version|Location)'
if [ ! -d /cx/aiter_main/.git ]; then
  timeout 300 git clone -q --depth 1 https://github.com/ROCm/aiter.git /cx/aiter_main 2>&1 | tail -2
fi
if [ -d /cx/aiter_main/.git ]; then
  (cd /cx/aiter_main && git log -1 --format='aiter_main %h %ci %s' && timeout 300 git submodule update --init --depth 1 -q 2>&1 | tail -1)
fi
if [ ! -d /cx/pyext_fd05/flydsl ]; then
  timeout 300 pip install -q --no-deps --target /cx/pyext_fd05 flydsl==0.5.0 2>&1 | grep -v WARNING | tail -2
fi
ls /cx/pyext_fd05 2>&1 | head -5
ls /cx/aiter_main/op_tests/multigpu_tests/ 2>&1 | grep -i mega
echo "===CTR_SETUP_DONE $(date -Is)"
