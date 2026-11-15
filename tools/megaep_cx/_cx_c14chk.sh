#!/bin/bash
# A C-rack node, read-only: GPU arch and driver options, UALink state, ROCm, containers and images, recent logins,
# the agentx monitor (does it start GPU work?), Slurm's view, KFD and VRAM. Ends with ===C14CHK_DONE.
echo "host=$(hostname) kernel=$(uname -r) up=$(uptime -p) rocm=$(cat /opt/rocm/.info/version 2>/dev/null)"
echo "gfx: $(grep -h gfx_target_version /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | awk '$2>0{print $2}' | sort | uniq -c | tr '\n' ' ')"
for p in gpu_recovery halt_if_hws_hang mtype_local noretry; do printf '%s=%s ' "$p" "$(cat /sys/module/amdgpu/parameters/$p 2>/dev/null)"; done; echo
echo "=== ualink"
for d in /sys/bus/pci/devices/*/ualink; do
  [ -d "$d" ] || continue
  printf '%s state=%s type=%s vpod=%s size=%s\n' "$(basename "$(dirname "$d")")" "$(cat "$d/accel_state" 2>/dev/null)" \
    "$(cat "$d/link_type" 2>/dev/null)" "$(cat "$d/vpod_id" 2>/dev/null)" "$(cat "$d/vpod_size" 2>/dev/null)"
done
echo "=== KFD $(ls /sys/class/kfd/kfd/proc | wc -l), VRAM MB per card:"
for f in /sys/class/drm/card*/device/mem_info_vram_used; do printf '%s ' $(( $(cat "$f") / 1000000 )); done; echo
echo "=== docker ps -a (newest 12)"
docker ps -a --format '{{.Names}} | {{.Status}} | {{.CreatedAt}} | {{.Image}}' 2>&1 | head -n 12
echo "=== running containers: CPU and their top processes"
docker stats --no-stream --format '{{.Name}} cpu={{.CPUPerc}} mem={{.MemUsage}}' 2>&1 | head -n 8
for c in $(docker ps --format '{{.Names}}' 2>/dev/null); do
  echo "-- $c"
  docker top "$c" -eo pid,etime,pcpu,args 2>&1 | sed -n '2,6p' | cut -c1-160
done
echo "=== images"
docker images --format '{{.Repository}}:{{.Tag}} {{.Size}} {{.CreatedSince}}' 2>&1 | head -n 12
echo "=== last logins"
last -n 12 -F 2>/dev/null | head -n 12
echo "=== agentx monitor"
ps -o pid,ppid,etime,args -p "$(pgrep -f 'agentx_[m]onitor' | head -n 1)" 2>/dev/null
head -n 40 /data/agentx_flash_400k_1106/agentx_monitor.py 2>/dev/null
grep -nE 'docker|subprocess|Popen|os.system|restart|launch' /data/agentx_flash_400k_1106/agentx_monitor.py 2>/dev/null | head -n 20
crontab -l 2>&1 | head -n 10
echo "=== slurm"
command -v sinfo >/dev/null && { sinfo -N -o '%N %T %E' 2>&1 | head -n 20; squeue -o '%i %u %T %M %N' 2>&1 | head -n 10; } || echo "no slurm client"
echo "=== disk"
df -h / /data 2>/dev/null
echo "===C14CHK_DONE $(date -Is)"
