#!/bin/bash
# C3-1 host, read-only: the q20c queue's results. Job 1: the RMSNorm + residual cost; job 2: AITER at 512 (its result
# tables); job 3: the layer's timing / check lines, the AITER tables if any, the foreign KFD holders that voided it.
# Ends with ===Q20SHOW_DONE.
cd /data/fizhang-cx || exit 1
echo "=== job 1"
grep -E '^(T [0-9]+: rmsnorm|===NORMCOST|--- norm)' quietrun_1_1.log
echo "=== job 2"
grep -E '^(=== 4|AITER |flydsl|--- ai_|ABORT)' quietrun_2_1.log | cut -c1-200
grep -iE 'per_layer|per layer|tokens_per_rank|latency|us\b' quietrun_2_1.log | grep -vE '^\[aiter\]' | head -n 30 | cut -c1-220
echo "=== job 3"
grep -E '^(run dir|cx_layer (built|up to date)|T [0-9]+ layer|check:|stress:|--- [a-z0-9_]+: rc|ABORT)' quietrun_3_1.log | cut -c1-300
echo "=== foreign holders (job 3)"
sort -u -k3 foreign.log 2>/dev/null | head -n 8 | cut -c1-200
echo "=== now"
ls /sys/class/kfd/kfd/proc
for d in /sys/class/kfd/kfd/proc/*; do
  [ -e "$d" ] || continue
  p=${d##*/}
  echo "pid $p: $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-120) | $(grep -o 'docker-[0-9a-f]\{12\}' /proc/$p/cgroup 2>/dev/null | head -n 1)"
done
sudo -n docker ps --format '{{.ID}} {{.Names}} {{.Status}}'
echo "===Q20SHOW_DONE $(date -Is)"
