#!/bin/bash
# C3-1 host: check that the files just uploaded are the expected versions (FILES = name:githash-prefix,...; checked on the
# raw upload, before any CR strip), strip CRs from the shell scripts, then run /cx/_cx_chain.sh in fizhang-cx with the
# variables in CHAIN_ENV (comma separated NAME=value; use + for spaces inside a value).
# While the chain runs, every KFD holder whose cgroup is not fizhang-cx's goes into foreign.log (/cx/foreign.log in the
# container); a run during which that file grew is void.
set -uo pipefail
cd /data/fizhang-cx || exit 1
for e in ${FILES//,/ }; do
  f=${e%%:*}
  want=${e#*:}
  got=$(git hash-object --no-filters "$f")
  if [ "${got:0:${#want}}" != "$want" ]; then
    echo "ABORT: $f is $got, want $want"
    echo "===DONE $(date -Is)"
    exit 1
  fi
  echo "ok $f $want"
done
sed -i 's/\x0d//' _cx_*.sh
cid=$(sudo -n docker inspect -f '{{.Id}}' fizhang-cx)
if [ ${#cid} -lt 32 ]; then
  echo "ABORT: no id for fizhang-cx"
  echo "===DONE $(date -Is)"
  exit 1
fi
: > foreign.log
touch /tmp/cx_host.flag
(
  while [ -e /tmp/cx_host.flag ]; do
    for d in /sys/class/kfd/kfd/proc/*; do
      p=${d##*/}
      c=$(cat /proc/$p/cgroup 2>/dev/null) || continue
      [ -n "$c" ] || continue
      case "$c" in
        *$cid*) ;;
        *) echo "$(date +%T) pid $p: $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-150)" >> foreign.log ;;
      esac
    done
    sleep 0.2
  done
) &
mon=$!
envs=(-e CX_HOSTMON=1)
for kv in ${CHAIN_ENV//,/ }; do envs+=(-e "${kv//+/ }"); done
sudo -n docker exec "${envs[@]}" fizhang-cx bash /cx/_cx_chain.sh
echo "chain rc=$?"
rm -f /tmp/cx_host.flag
wait $mon
if [ -s foreign.log ]; then
  echo "foreign KFD holders during the chain: $(wc -l < foreign.log) samples"
  sort -u -k2,3 foreign.log | head -n 12
else
  echo "no foreign KFD holder during the chain"
fi
echo "===DONE $(date -Is)"
