# usage: A=first B=last bash _cx_aitlines.sh [FILE]: lines A..B of AITER's mega_moe.py (or FILE) in the container
f=${1:-/app/aiter/aiter/ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py}
docker exec fizhang-cx sed -n "${A},${B}p" "$f"
echo "===AITLINES_DONE"
