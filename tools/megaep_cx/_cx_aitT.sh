# usage: bash _cx_aitT.sh DIR: the AITER bench lines of quietrun_old/DIR (or the current logs if DIR is "cur") that
# say which T a per_layer belongs to, in log order
cd /data/fizhang-cx || exit 1
if [ "$1" = cur ]; then fs=$(ls quietrun_*.log); else fs=$(ls quietrun_old/"$1"/quietrun_*.log); fi
for f in $fs; do
  echo "=== $f"
  grep -n -E 'per_layer_us|num_tokens|tokens_per_rank|--tokens|AIT[^ ]* *[0-9]|^ait|T=[0-9]+|aiter.*[0-9]{3,5}' "$f" | grep -v 'profiler lost' | head -n 80
done
echo "===AITT_DONE"
