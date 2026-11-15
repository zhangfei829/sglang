#!/bin/bash
# after an unexpected reboot of C1: was it a crash or a clean reboot, and what ran last (read-only)
echo "=== uptime"; uptime -s
echo "=== last reboot / shutdown"; last -x -n 12 reboot shutdown 2>/dev/null
echo "=== boots"; journalctl --list-boots --no-pager 2>/dev/null | tail -n 4
echo "=== previous boot: last 40 lines"; journalctl -b -1 -n 40 --no-pager -o short-precise 2>/dev/null
echo "=== previous boot: kernel amdgpu / error lines (last 60)"
journalctl -b -1 -k --no-pager -o short-precise 2>/dev/null | grep -iE 'amdgpu|kfd|panic|mce|machine check|hung|watchdog|nmi|error|fatal|reset|xgmi|ualink' | tail -n 60
echo "=== previous boot: shutdown / reboot requests"
journalctl -b -1 --no-pager -o short-precise 2>/dev/null | grep -iE 'systemd-logind.*(power|reboot)|reboot|shutting down|Stopping session|sudo.*(reboot|shutdown)|ipmi' | tail -n 20
echo "=== q106 and its logs"
ls -la --time-style=full-iso /data/fizhang-cx/q106.log /data/fizhang-cx/quietrun_*.log 2>&1 | tail -n 8
for f in /data/fizhang-cx/q106.log /data/fizhang-cx/quietrun_*.log; do
  [ -s "$f" ] && { echo "--- $f"; tail -n 15 "$f"; }
done
echo "=== pstore / crash dumps"; ls -la /sys/fs/pstore /var/crash 2>&1 | tail -n 10
echo "=== containers"; docker ps --format '{{.Names}} {{.Status}}' 2>&1
echo "=== kfd"; ls /sys/class/kfd/kfd/proc 2>&1
echo "===BOOTCHK_DONE"
