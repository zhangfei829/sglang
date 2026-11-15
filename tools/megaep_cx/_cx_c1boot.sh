#!/bin/bash
# C1 host, read-only: why the node went down before this boot (end of the previous boot's kernel log, GPU errors), my
# last runs before it, the amdgpu module and UALink state now. Ends with ===C1BOOT_DONE.
echo "=== boots"
last -x -n 10 reboot shutdown 2>&1 | head -n 10
echo "=== journal boots"
journalctl --list-boots --no-pager 2>&1 | tail -n 5
echo "=== previous boot: last kernel lines"
journalctl -k -b -1 --no-pager -n 12 2>&1 | cut -c1-220
echo "=== previous boot: GPU error / hang / reset / panic lines (last 20)"
journalctl -k -b -1 --no-pager 2>&1 | grep -iE 'amdgpu.*(error|fail|hang|timeout|reset|fault)|hws|mce|panic|watchdog|soft lockup' |
  tail -n 20 | cut -c1-220
echo "=== my runs (latest 6)"
ls -lt /data/fizhang-cx/runs 2>&1 | head -n 7
echo "=== quietrun.log tail"
tail -n 8 /data/fizhang-cx/quietrun.log 2>&1
echo "=== amdgpu now"
echo "loaded: $(lsmod | grep -c '^amdgpu'), halt_if_hws_hang=$(cat /sys/module/amdgpu/parameters/halt_if_hws_hang 2>&1)"
echo "UALink: $(cat /sys/class/drm/card*/device/ualink/accel_state 2>/dev/null | tr '\n' ' ')"
echo "this boot GPU errors: $(journalctl -k -b 0 --no-pager 2>&1 | grep -ciE 'amdgpu.*(error|fail|hang|timeout|fault)')"
echo "===C1BOOT_DONE $(date -Is)"
