#!/bin/bash
# C1 host, read-only: the GPU error lines of this boot (first and last 8, distinct messages with counts), and the
# kernel lines around my last runs of the previous boot (17:00-17:40). Ends with ===C1ERR_DONE.
P='amdgpu.*(error|fail|hang|timeout|fault)'
echo "=== this boot, first 8"
journalctl -k -b 0 --no-pager 2>&1 | grep -iE "$P" | head -n 8 | cut -c1-220
echo "=== this boot, last 8"
journalctl -k -b 0 --no-pager 2>&1 | grep -iE "$P" | tail -n 8 | cut -c1-220
echo "=== this boot, distinct messages"
journalctl -k -b 0 --no-pager -o cat 2>&1 | grep -iE "$P" | sed 's/[0-9a-fx]\{6,\}/N/g' | sort | uniq -c | sort -rn | head -n 10
echo "=== previous boot 17:00-17:40 GPU lines"
journalctl -k -b -1 --no-pager --since '2026-11-13 17:00' --until '2026-11-13 17:40' 2>&1 | grep -iE "$P|amdgpu" | tail -n 12 | cut -c1-220
echo "=== previous boot, first error after 17:00"
journalctl -k -b -1 --no-pager --since '2026-11-13 17:00' 2>&1 | grep -iE "$P" | head -n 4 | cut -c1-220
echo "===C1ERR_DONE $(date -Is)"
