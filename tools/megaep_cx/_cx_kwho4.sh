#!/bin/bash
# C3-1 host, read-only: every sudo command 2026-11-13 14:25 .. now except fizhang's and jiahzhou's bench pkills (who
# ran what before the container stops at 14:35:25 / 15:07:09 and the session kills at 15:06:52); then what runs now.
# Ends with ===KWHO4_DONE.
echo "=== sudo commands since 14:25 (not fizhang, not the bench_ep pkills)"
sudo -n journalctl --since "2026-11-13 14:25:00" --no-pager -o short-iso _COMM=sudo 2>&1 | grep 'COMMAND=' |
  grep -v ' fizhang : ' | grep -v 'bench_ep.py' | cut -c1-260 | tail -n 60
echo "=== containers now"
sudo -n docker ps --format '{{.Names}} {{.Status}}' 2>&1
echo "=== KFD holders now: $(ls /sys/class/kfd/kfd/proc | wc -l)"
echo "=== logged in now"
who
echo "===KWHO4_DONE $(date -Is)"
