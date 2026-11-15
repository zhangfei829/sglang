#!/bin/bash
# read-only: BMC event log around the reset, amdgpu state after the boot, disk pressure
echo "=== BMC SEL (last 25)"
(ipmitool sel elist 2>/dev/null || ipmiutil sel -e 2>/dev/null) | tail -n 25
echo "=== IPMI watchdog"; ipmitool mc watchdog get 2>/dev/null | head -n 12
echo "=== amdgpu module"; lsmod | grep -E '^amdgpu' || echo "amdgpu not loaded"
echo "=== modprobe blacklist / cmdline"; cat /proc/cmdline
grep -rhs amdgpu /etc/modprobe.d/ | head -n 8
echo "=== this boot: kernel amdgpu lines (first 15, last 15)"
journalctl -b 0 -k --no-pager -o short-precise 2>/dev/null | grep -i amdgpu > /tmp/_cx_bk_amd.txt
wc -l < /tmp/_cx_bk_amd.txt; head -n 15 /tmp/_cx_bk_amd.txt; echo ...; tail -n 15 /tmp/_cx_bk_amd.txt
echo "=== previous boot: last kernel lines (any)"
journalctl -b -1 -k --no-pager -o short-precise 2>/dev/null | tail -n 12
echo "=== rasdaemon errors (last 15)"; ras-mc-ctl --errors 2>/dev/null | tail -n 15
echo "=== disk"; df -h / /data 2>/dev/null
echo "=== who is logged in / recent logins"; who; last -n 8 2>/dev/null | head -n 8
echo "=== docker containers (all)"; docker ps -a --format '{{.Names}} {{.Status}}' 2>&1 | head -n 12
echo "===BOOTCHK2_DONE"
