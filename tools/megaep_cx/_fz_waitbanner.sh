#!/bin/bash
# On the jump host: poll node $1's ssh banner every 10 s until it answers, at most MAXS (default 900) seconds
ip=$1
t0=$(date +%s)
while :; do
  b=$(timeout 8 bash -c "exec 3<>/dev/tcp/$ip/22 && head -c 24 <&3" 2>/dev/null)
  el=$(( $(date +%s) - t0 ))
  if [ -n "$b" ]; then
    echo "$ip up after $el s: $b $(date -Is)"
    break
  fi
  if [ "$el" -gt "${MAXS:-900}" ]; then
    echo "$ip still down after $el s $(date -Is)"
    break
  fi
  sleep 10
done
echo "===WB_DONE"
