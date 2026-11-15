#!/bin/bash
# Read-only: flydsl tdm_ops descriptor words for plain 2D tile ops (in fizhang-cx)
F=/usr/local/lib/python3.12/dist-packages/flydsl/expr/rocdl/tdm_ops.py
echo "=== lines 229-300 (make_tensor_descriptor_2d head)"
sed -n '229,300p' "$F"
echo "=== lines 440-504 (group0 / group1 words)"
sed -n '440,504p' "$F"
echo "=== lines 1178-1240 (tensor_load_2d / tensor_store_2d)"
sed -n '1178,1240p' "$F"
echo "===AIREAD5_DONE"
