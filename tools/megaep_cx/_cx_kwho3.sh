#!/bin/bash
# C3-1 host, read-only: the journal at the session kills of 2026-11-13 15:06:52 and 15:29, without kubelet / sudo
# lines; the disk use of / and /data (kubelet reports DiskPressure); how much fizhang's own dirs take. Ends with
# ===KWHO3_DONE.
for w in "15:06:30|15:07:15" "15:28:40|15:30:30"; do
  a=${w%|*} b=${w#*|}
  echo "=== journal 2026-11-13 $a .. $b (no kubelet, no sudo)"
  sudo -n journalctl --since "2026-11-13 $a" --until "2026-11-13 $b" --no-pager -o short-iso 2>&1 |
    grep -vE 'kubelet\[|sudo\[|pam_unix\(sudo' | cut -c1-220 | head -n 50
done
echo "=== df"
df -h / /data /var/lib/docker 2>&1
echo "=== fizhang dirs"
du -sh /data/fizhang-cx /home/fizhang 2>/dev/null
echo "===KWHO3_DONE $(date -Is)"
