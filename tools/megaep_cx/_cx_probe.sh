#!/bin/bash
# Node idle probe (read only): GPU holders, VRAM per card, containers, logged-in users, top host processes, disk.
v=""
for f in /sys/class/drm/card*/device/mem_info_vram_used; do [ -r "$f" ] && v="$v$(( $(cat "$f") / 1000000 ))/"; done
echo "host=$(hostname) up_s=$(cut -d. -f1 /proc/uptime) load=$(cut -d' ' -f1-3 /proc/loadavg) kfd=$(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l) vramMB=[$v] rootfree=$(df -h / | awk 'NR==2{print $4}') datafree=$(df -h /data 2>/dev/null | awk 'NR==2{print $4}')"
for p in $(ls /sys/class/kfd/kfd/proc 2>/dev/null); do echo "kfdpid $p: $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-120)"; done
echo "ctrs: $(docker ps --format '{{.Names}}({{.RunningFor}})' 2>/dev/null | tr '\n' ' ')"
echo "imgs: $(docker images --format '{{.Repository}}:{{.Tag}}' 2>/dev/null | grep -E 'fw-bringup|atom' | head -n 6 | tr '\n' ' ')"
echo "who: $(who | awk '{print $1"@"$5}' | sort -u | tr '\n' ' ')"
ps -eo pid,user,pcpu,etime,args --sort=-pcpu | sed -n '2,4p' | cut -c1-150
echo "===DONE"
