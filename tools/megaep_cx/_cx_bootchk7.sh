#!/bin/bash
# read-only, after C7 went silent during q108's p2p job: crash or reboot, what ran last, the BMC's view, amdgpu now
echo "=== uptime"; uptime -s
echo "=== boots"; journalctl --list-boots --no-pager 2>/dev/null | tail -n 4
echo "=== previous boot: last 30 lines"; journalctl -b -1 -n 30 --no-pager -o short-precise 2>/dev/null
echo "=== previous boot: kernel amdgpu / error lines (last 50)"
journalctl -b -1 -k --no-pager -o short-precise 2>/dev/null |
  grep -iE 'amdgpu|kfd|panic|mce|machine check|hung|watchdog|nmi|error|fatal|reset|xgmi|ualink|aer|pcie' | tail -n 50
echo "=== previous boot: reboot / shutdown requests"
journalctl -b -1 --no-pager -o short-precise 2>/dev/null |
  grep -iE 'systemd-logind.*(power|reboot)|reboot|shutting down|sudo.*(reboot|shutdown)|ipmi' | tail -n 12
echo "=== q108 and its logs"
ls -la --time-style=full-iso /data/fizhang-cx/q108.log /data/fizhang-cx/quietrun_*.log 2>&1 | tail -n 8
for f in /data/fizhang-cx/q108.log /data/fizhang-cx/quietrun_*.log; do
  [ -s "$f" ] && { echo "--- $f"; tail -n 25 "$f"; }
done
echo "=== run 1114_202723"
ls -la --time-style=full-iso /data/fizhang-cx/runs/1114_202723 2>&1 | tail -n 8
for f in /data/fizhang-cx/runs/1114_202723/*.log; do
  [ -s "$f" ] && { echo "--- $f"; tail -n 25 "$f"; }
done
echo "=== kl/cx_p2p build state"
ls -la --time-style=full-iso /data/fizhang-cx/kl/cx_p2p /data/fizhang-cx/kl/cx_p2p.built.hip 2>&1
md5sum /data/fizhang-cx/kl/cx_p2p.hip /data/fizhang-cx/kl/cx_p2p.built.hip 2>&1
echo "=== BMC SEL (last 25)"
(ipmitool sel elist 2>/dev/null || ipmiutil sel -e 2>/dev/null) | tail -n 25
echo "=== IPMI watchdog"; ipmitool mc watchdog get 2>/dev/null | head -n 8
echo "=== pstore / crash dumps"; ls -la /sys/fs/pstore /var/crash 2>&1 | tail -n 8
echo "=== amdgpu module"; lsmod | grep -E '^amdgpu' || echo "amdgpu not loaded"
echo "=== cmdline / modprobe.d"; cat /proc/cmdline; grep -rhs amdgpu /etc/modprobe.d/ | head -n 6
echo "=== kfd"; ls /sys/class/kfd/kfd/proc 2>&1 | head -n 5
echo "=== containers"; docker ps -a --format '{{.Names}} {{.Status}}' 2>&1 | head -n 12
echo "===BOOTCHK7_DONE"
