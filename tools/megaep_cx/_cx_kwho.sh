#!/bin/bash
# C3-1 host, read-only: what stopped the containers and killed fizhang's processes in the last SINCE (default 3h):
# docker kill / stop events, docker daemon restarts, the sudo commands in the journal that stop containers or kill
# processes, recent logins. Ends with ===KWHO_DONE.
SINCE=${SINCE:-3h}
echo "now $(date -Is), $(uptime -p)"
echo "=== docker kill / stop events"
sudo -n docker events --since "$SINCE" --until "$(date +%s)" --filter event=kill --filter event=stop \
  --format '{{.Time}} {{.Action}} {{.Actor.Attributes.name}} {{.Actor.Attributes.signal}}' 2>&1 |
  while read -r ts act name sig; do echo "$(date -d @"$ts" -Is) $act $name $sig"; done | tail -n 60
echo "=== docker daemon starts / stops"
sudo -n journalctl -u docker --since "-$SINCE" --no-pager 2>&1 | grep -iE 'starting|stopping|started|stopped' | tail -n 10
echo "=== sudo commands that stop containers or kill processes"
sudo -n journalctl --since "-$SINCE" --no-pager _COMM=sudo 2>&1 |
  grep -E 'COMMAND=.*(docker (kill|stop|rm|restart)|pkill|killall|kill )' | cut -c1-300 | tail -n 40
echo "=== logins"
last -n 20 -F | head -n 20
echo "===KWHO_DONE $(date -Is)"
