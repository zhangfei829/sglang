#!/bin/bash
# C3-1 host, read-only: the system journal around the container stops of 2026-11-13 (14:35:25, 15:07:09) and the
# session kills (15:06:52), minus the sudo lines; then the timers and the services that could do it. Ends with
# ===KWHO2_DONE.
for w in "14:35:15|14:36:05" "15:06:40|15:07:45" "15:28:00|15:31:00"; do
  a=${w%|*} b=${w#*|}
  echo "=== journal 2026-11-13 $a .. $b"
  sudo -n journalctl --since "2026-11-13 $a" --until "2026-11-13 $b" --no-pager -o short-iso 2>&1 |
    grep -vE 'sudo\[|pam_unix\(sudo' | cut -c1-260 | head -n 60
done
echo "=== timers"
systemctl list-timers --all --no-pager 2>&1 | head -n 30
echo "=== services with reservation / cleanup / conductor in the name"
systemctl list-units --all --no-pager 2>&1 | grep -iE 'reserv|clean|conduct|slurm|kill|reclaim|lease' | head -n 20
echo "===KWHO2_DONE $(date -Is)"
