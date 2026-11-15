#!/bin/bash
# read-only: in boot $B (default -1) of this node, the "Failed to resume KFD" kernel lines (count, first, last), the
# kernel lines just before the first one, and the last kernel lines of that boot
B=${B:--1}
journalctl -b "$B" -k --no-pager -o short-precise 2>/dev/null > /tmp/_cx_kfdmsg.txt
echo "=== boot $B: $(wc -l < /tmp/_cx_kfdmsg.txt) kernel lines, $(head -n 1 /tmp/_cx_kfdmsg.txt | cut -c1-22) .. $(tail -n 1 /tmp/_cx_kfdmsg.txt | cut -c1-22)"
n=$(grep -c 'Failed to resume KFD' /tmp/_cx_kfdmsg.txt)
echo "Failed to resume KFD: $n lines"
if [ "$n" -gt 0 ]; then
  echo "--- first 3"; grep -m 3 'Failed to resume KFD' /tmp/_cx_kfdmsg.txt
  echo "--- last 2"; grep 'Failed to resume KFD' /tmp/_cx_kfdmsg.txt | tail -n 2
  first=$(grep -n -m 1 'Failed to resume KFD' /tmp/_cx_kfdmsg.txt | cut -d: -f1)
  echo "--- 12 kernel lines before the first"
  head -n $((first - 1)) /tmp/_cx_kfdmsg.txt | tail -n 12
  echo "--- per minute"
  grep 'Failed to resume KFD' /tmp/_cx_kfdmsg.txt | cut -c1-12 | uniq -c | tail -n 40
fi
echo "--- other amdgpu / kfd kernel lines (not that one), last 25"
grep -iE 'amdgpu|kfd' /tmp/_cx_kfdmsg.txt | grep -v 'Failed to resume KFD' | tail -n 25
echo "--- last 8 kernel lines of the boot"
tail -n 8 /tmp/_cx_kfdmsg.txt
echo "===KFDMSG_DONE"
