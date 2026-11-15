#!/bin/bash
# Host, read-only: the KFD holders now (pid, container, elapsed, command), the running containers, the logins.
# Ends with ===STAT_DONE.
echo "now $(date -Is) $(hostname) $(uptime -p)"
n=0
for d in /sys/class/kfd/kfd/proc/*; do
  [ -e "$d" ] || continue
  n=$((n + 1))
  p=${d##*/}
  c=$(grep -o -m 1 -E '[0-9a-f]{64}' /proc/$p/cgroup 2>/dev/null | head -n 1)
  nm=host
  [ -n "$c" ] && nm=$(sudo -n docker inspect -f '{{.Name}}' "$c" 2>/dev/null || echo "${c:0:12}")
  [ "$n" -le 6 ] && echo "kfd pid $p [$nm] $(ps -o etime=,args= -p "$p" 2>/dev/null | cut -c1-140)"
done
echo "KFD holders: $n"
sudo -n docker ps --format '{{.Names}} | {{.Status}} | {{.Image}}' 2>&1 | head -n 12
who | cut -c1-80
echo "===STAT_DONE $(date -Is)"
