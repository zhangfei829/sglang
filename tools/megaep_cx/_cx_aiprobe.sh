#!/bin/bash
# In fizhang-cx (read only, no GPU): which AITER / MORI / FlyDSL the image has, and whether AITER's Mega bench is there.
cd /tmp || exit 1
git -C /app/aiter log -1 --format='app/aiter %h %ci %s' 2>&1 | head -n 1
git -C /app/aiter status --short 2>&1 | head -n 5
ls /app 2>&1 | head -n 20
ls /app/aiter/op_tests/multigpu_tests/ 2>&1 | grep -i mega
# find_spec on top-level names only: it locates a package without running it (an import could open the GPU)
python3 - <<'EOF' 2>&1 | tail -n 8
import importlib.util
for m in ("mori", "flydsl", "aiter"):
    s = importlib.util.find_spec(m)
    print(m, "->", s.origin if s else None, list(s.submodule_search_locations or []) if s else "")
EOF
ls -d /app/aiter/3rdparty/* /opt/mori* /app/mori* 2>&1 | head -n 8
ls /app/aiter/aiter/jit 2>&1 | grep -c '\.so$'
echo "===AIPROBE_DONE $(date -Is)"
