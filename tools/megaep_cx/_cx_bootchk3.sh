#!/bin/bash
# read-only: how amdgpu got loaded after the previous boots (by a unit, a cron job or a person), and the KFD state now
for b in -1 -2; do
  echo "=== boot $b: start and the first amdgpu init lines"
  journalctl -b $b --no-pager -o short-precise -n 1 --reverse 2>/dev/null | tail -n 1
  journalctl -b $b --no-pager -o short-precise 2>/dev/null | head -n 1
  journalctl -b $b -k --no-pager -o short-precise 2>/dev/null | grep -m 3 -iE 'amdgpu.*(initializing|Initialized|kfd)|\[drm\] amdgpu' 
  echo "--- modprobe / insmod / sudo around the load"
  journalctl -b $b --no-pager -o short-precise 2>/dev/null | grep -m 8 -iE 'modprobe|insmod|amdgpu-load|gpu.*\.service|COMMAND=.*(modprobe|amdgpu)'
done
echo "=== units / cron mentioning amdgpu"
grep -rls amdgpu /etc/systemd/system /lib/systemd/system /etc/cron.d /etc/rc.local /etc/crontab 2>/dev/null | head -n 8
crontab -l 2>/dev/null | grep -i -E 'amdgpu|modprobe' | head -n 4
echo "=== now"; date -Is; lsmod | grep -cE '^amdgpu'; ls /sys/class/kfd/kfd/proc 2>&1 | head -n 3
echo "===BOOTCHK3_DONE"
