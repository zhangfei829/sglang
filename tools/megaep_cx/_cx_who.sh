#!/bin/bash
# C3-1 host, read-only: who holds the KFD now (pid, user, elapsed, command, and two parent levels), then the KFD holder
# count sampled every 0.5 s for SECS s (default 30) as one digit a sample. Ends with ===WHO_DONE.
SECS=${SECS:-30}
echo "now $(date -Is)"
for d in /sys/class/kfd/kfd/proc/*; do
  [ -e "$d" ] || continue
  p=${d##*/}
  ps -o pid=,ppid=,user=,etime=,args= -p "$p" 2>/dev/null | cut -c1-200
  pp=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  for lvl in 1 2; do
    [ -n "$pp" ] && [ "$pp" != 1 ] || break
    echo "  parent: $(ps -o pid=,user=,etime=,args= -p "$pp" 2>/dev/null | cut -c1-200)"
    pp=$(ps -o ppid= -p "$pp" 2>/dev/null | tr -d ' ')
  done
done
s=""
for i in $(seq $((SECS * 2))); do
  n=$(ls /sys/class/kfd/kfd/proc | wc -l)
  [ "$n" -gt 9 ] && n=9
  s="$s$n"
  sleep 0.5
done
echo "KFD holders every 0.5 s: $s"
echo "waiter: $(pgrep -af '[_]cx_quietrun' | head -n 1)"
tail -n 3 /data/fizhang-cx/quietrun.log
echo "===WHO_DONE $(date -Is)"
