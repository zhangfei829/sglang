#!/bin/bash
# on the jump host: poll C1's sshd every 15 s until it sends its banner (at most MAXS seconds, default 1800)
end=$(( $(date +%s) + ${MAXS:-1800} ))
while [ "$(date +%s)" -lt "$end" ]; do
  b=$(timeout 15 nc 10.210.11.19 22 0<&- 2>/dev/null | head -c 20)
  if [ -n "$b" ]; then
    echo "BANNER_OK $(date -Is) $b"
    exit 0
  fi
  echo "no banner $(date -Is)"
  sleep 15
done
echo "BANNER_TIMEOUT $(date -Is)"
