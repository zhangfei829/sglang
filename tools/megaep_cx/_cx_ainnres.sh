# usage: bash _cx_ainnres.sh RUNID...: for each run dir, the layer result lines and, from its AITER logs
# (_cx_aiternn.sh), every variant header followed by the per_layer lines it printed
cd /data/fizhang-cx/runs || exit 1
for r in "$@"; do
  echo "##### $r"
  grep -h -E '^T [0-9]+ layer' "$r"/ly_*_p0_r*.log 2>/dev/null | cut -c1-60
  for f in "$r"/ai_*_r*.log; do
    [ -e "$f" ] || continue
    echo "=== $f"
    grep -E '=== AINN (variant|end)|per_layer_us|per_layer|ABORT|Error|error:' "$f" | grep -v -E 'profiler lost|UserWarning' | head -n 40
  done
done
echo "===AINNRES_DONE"
