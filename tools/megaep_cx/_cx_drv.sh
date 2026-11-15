#!/usr/bin/env bash
# Read-only, host side: is the amdgpu driver on its way after a boot, or does someone have to load it.
uptime
echo "== amd modules"; ls /sys/module | grep -E '^amd' || echo "no amd* module loaded"
echo "== modprobe config"; grep -rn amdgpu /etc/modprobe.d /etc/modules-load.d /etc/modules 2>/dev/null || echo "no amdgpu line"
echo "== unit files"; systemctl list-unit-files --no-pager 2>/dev/null | grep -iE 'amd|gpu|rocm|kfd|modprobe' || echo "none"
echo "== pending jobs"; systemctl list-jobs --no-pager 2>/dev/null | head -n 20
echo "== failed units"; systemctl --failed --no-pager 2>/dev/null | head -n 20
echo "== kernel log, amdgpu"; sudo -n dmesg -T 2>/dev/null | grep -iE 'amdgpu|kfd' | tail -n 15
echo "== kernel log, tail"; sudo -n dmesg -T 2>/dev/null | tail -n 8
echo "== previous boot, last lines"; sudo -n journalctl -b -1 -n 12 --no-pager 2>/dev/null
echo "== AMD PCI display functions"; lspci -d 1002: 2>/dev/null | grep -icE 'display|processing' 
echo "===DONE $(date -Is)==="
