#!/bin/bash
# read-only, host: kernel messages between FROM and TO (UTC, YYYY-MM-DDTHH:MM:SS), the count of all, then the amdgpu /
# link / error ones. FROM=... TO=... bash _cx_kmsg.sh
FROM=${FROM:?} TO=${TO:?}
FROM=${FROM/T/ } TO=${TO/T/ }
echo "kernel messages $FROM .. $TO (UTC)"
journalctl -k -o short-iso --utc --since "$FROM" --until "$TO" --no-pager > /tmp/cx_kmsg.txt 2>&1
echo "lines: $(wc -l < /tmp/cx_kmsg.txt)"
grep -i -E 'amdgpu|xgmi|ualink|link|error|fail|reset|ras|hang|timeout' /tmp/cx_kmsg.txt | head -n 60
echo "===KMSG_DONE"
