#!/bin/bash
# read-only node check before moving work here: driver, UALink, KFD, VRAM, clocks, disk, image
echo "host=$(hostname) up=$(uptime -p) kernel=$(uname -r)"
echo "amdgpu loaded=$(lsmod | grep -c '^amdgpu') version=$(cat /sys/module/amdgpu/version 2>/dev/null)"
for p in noretry halt_if_hws_hang mtype_local gpu_recovery; do
  echo "  $p=$(cat /sys/module/amdgpu/parameters/$p 2>/dev/null)"
done
echo "UALink: $(cat /sys/class/drm/card*/device/ualink/accel_state 2>/dev/null | tr '\n' ' ')"
echo "kfd holders: $(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)"
v=""; for f in /sys/class/drm/card*/device/mem_info_vram_used; do [ -r "$f" ] && v="$v$(( $(cat "$f") / 1000000 ))/"; done
echo "vramMB=[$v]"
echo "this boot GPU errors: $(journalctl -k -b 0 --no-pager 2>&1 | grep -ciE 'amdgpu.*(error|fail|hang|timeout|fault)')"
journalctl -k -b 0 --no-pager 2>&1 | grep -iE 'amdgpu.*(error|fail|hang|timeout|fault)' | tail -n 5 | cut -c1-200
echo "reboots: $(last -x -n 6 reboot 2>/dev/null | head -n 6 | awk '{print $5,$6,$7,$8}' | tr '\n' ';')"
df -h /data / 2>/dev/null | tail -n 2
ls -d /data/fizhang-cx 2>&1
docker images --format '{{.Repository}}:{{.Tag}} {{.ID}}' 2>/dev/null | grep -E 'gfx1250-atom-k3-20261113'
echo "===NODECHK_DONE"
