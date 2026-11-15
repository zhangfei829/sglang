#!/bin/bash
# In fizhang-cx: how to run AITER's bench_mega_moe.py here (read only: options, imports, versions). No GPU work.
cd /cx/aiter_main || exit 1
echo "aiter commit: $(git rev-parse --short HEAD 2>/dev/null)"
B=op_tests/multigpu_tests/bench_mega_moe.py
ls -la $B op_tests/multigpu_tests/test_mega_moe_gfx1250.py
echo "--- options"
grep -nE 'add_argument' $B | sed 's/^ *//' | cut -c1-200
echo "--- profile / table / stage names"
grep -nE 'stage2_fused|stage1_fused|profile|record_function|combine|sync' $B | head -n 40 | cut -c1-200
echo "--- python / torch / aiter / mori"
which python3
python3 -c 'import torch; print("torch", torch.__version__, torch.version.hip)' 2>&1 | tail -n 2
pip list 2>/dev/null | grep -iE '^(aiter|flydsl|mori|torch|triton) '
ls -d /cx/aiter_main/aiter /cx/pyext_fd05/* 2>&1 | head -n 10
ls /cx/pyext_fd05 | head -n 20
ls /cx/*.sh 2>/dev/null | head -n 40
echo "===DONE"
