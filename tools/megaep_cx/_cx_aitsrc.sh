# usage: bash _cx_aitsrc.sh: where AITER's MegaMoEGfx1250 takes next_topk_ids, and the streams / events around it
f=$(docker exec fizhang-cx bash -lc 'grep -rl "def prefetch_compact_plan" / --include=*.py 2>/dev/null | head -n 3')
echo "files: $f"
for p in $f; do
  echo "=== $p"
  docker exec fizhang-cx grep -n -E 'next_topk_ids|prefetch_compact_plan|Stream\(|wait_stream|record_event|wait_event|Event\(|side|_plan_stream|torch.cuda.stream' "$p" | head -n 80
done
echo "===AITSRC_DONE"
