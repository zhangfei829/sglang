#!/bin/bash
# Host side, read only: GPU holders, VRAM per card, recent amdgpu kernel messages (faults, resets, MES errors).
echo "kfd: $(ls /sys/class/kfd/kfd/proc 2>/dev/null | tr '\n' ' ')"
v=""
for f in /sys/class/drm/card*/device/mem_info_vram_used; do [ -r "$f" ] && v="$v$(( $(cat "$f") / 1000000 ))/"; done
echo "vramMB=[$v]"
dmesg -T 2>/dev/null | grep -iE 'amdgpu|kfd|gpu reset|mes' | tail -n 25
echo "===DONE"
