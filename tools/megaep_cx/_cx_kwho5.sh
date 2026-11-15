#!/bin/bash
# C3-1 host, read-only: kick_script runs and container stops since 14:00, who is on the node, its containers and KFD.
# Ends with ===KWHO5_DONE.
echo "=== kick_script / docker stop|kill|start by sudo since 14:00"
sudo -n journalctl --since "2026-11-13 14:00:00" --no-pager -o short-iso _COMM=sudo 2>&1 | grep 'COMMAND=' |
  grep -E 'kick|docker (stop|kill|rm|start|restart)|loginctl|systemctl (stop|kill)' | cut -c1-220 | tail -n 20
echo "=== docker kill/stop events since 14:00"
sudo -n docker events --since "2026-11-13T14:00:00" --until "$(date -Is)" --filter event=kill --filter event=stop \
  --format '{{.Time}} {{.Action}} {{.Actor.Attributes.name}} {{.Actor.Attributes.signal}}' 2>&1 | tail -n 30
echo "=== containers (all)"
sudo -n docker ps -a --format '{{.Names}} {{.Status}}' 2>&1 | head -n 20
echo "=== KFD holders: $(ls /sys/class/kfd/kfd/proc | wc -l)"
echo "=== who"
who
uptime
echo "===KWHO5_DONE $(date -Is)"
