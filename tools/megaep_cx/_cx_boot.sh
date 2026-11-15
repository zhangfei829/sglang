#!/bin/bash
# Host, read-only: boot history and the end of the previous boot (what rebooted the node), current GPU state.
set -uo pipefail
echo "booted: $(uptime -s)"
last -x -F reboot shutdown 2>/dev/null | head -6
sudo -n journalctl --list-boots --no-pager 2>/dev/null | tail -4
echo "--- previous boot: last 30 kernel lines"
sudo -n journalctl -b -1 -k -n 30 --no-pager 2>/dev/null | cut -c1-200
echo "--- previous boot: reboot / shutdown / watchdog / gpu reset lines"
sudo -n journalctl -b -1 --no-pager 2>/dev/null | grep -iE 'reboot|shutdown|power.?off|watchdog|logind|gpu reset|ring .* timeout|mes.*fail' | tail -15 | cut -c1-200
echo "--- this boot: gpu"
sudo -n dmesg 2>/dev/null | grep -iE 'amdgpu.*(error|fail|reset|timeout)|kfd.*(error|fail)' | tail -8 | cut -c1-200
echo "kfd: $(ls /sys/class/kfd/kfd/proc 2>/dev/null | tr '\n' ' ')"
echo ===DONE
