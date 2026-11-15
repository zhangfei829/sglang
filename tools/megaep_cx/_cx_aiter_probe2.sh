#!/bin/bash
# In fizhang-cx: the usage notes and the options of AITER's bench_mega_moe.py (read only)
B=/cx/aiter_main/op_tests/multigpu_tests/bench_mega_moe.py
sed -n '1,80p' $B
echo "--- argparse"
sed -n '1580,1730p' $B
echo "--- profile table printing"
grep -nE 'def .*table|print\(.*(us|kernel)' $B | head -n 30 | cut -c1-200
echo "===DONE"
