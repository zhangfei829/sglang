#!/bin/bash
# C3-1 host: wait until someone else has loaded amdgpu (this script never loads, unloads or resets the driver and never
# touches another container), let the loader finish, start fizhang-cx and run /cx/_cx_chain.sh in it. Ends with ===DONE.
set -uo pipefail
WAITDRV=${WAITDRV:-28800}
CTR=fizhang-cx
t0=$(date +%s)
el() { echo $(($(date +%s) - t0)); }
ngpu() {
  local c=0 f v
  for f in /sys/class/kfd/kfd/topology/nodes/*/gpu_id; do
    v=$(cat "$f" 2>/dev/null)
    [ -n "$v" ] && [ "$v" != 0 ] && c=$((c + 1))
  done
  echo $c
}
echo "start $(date -Is), up since $(uptime -s): waiting for /dev/kfd and 4 GPU nodes"
while [ ! -e /dev/kfd ] || [ "$(ngpu)" -lt 4 ]; do
  if [ "$(el)" -ge "$WAITDRV" ]; then echo "NO_DRIVER after ${WAITDRV}s"; echo "===DONE $(date -Is)"; exit 2; fi
  sleep 10
done
echo "driver up at +$(el)s ($(date -Is)): $(ngpu) GPU nodes, amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null)"
quiet=0
while [ $quiet -lt 12 ]; do
  if pgrep -x modprobe > /dev/null || pgrep -f '[p]erf_setup' > /dev/null; then quiet=0; else quiet=$((quiet + 1)); fi
  sleep 5
done
echo "no modprobe / perf setup for 60 s at +$(el)s"
echo "modules: $(ls /sys/module | grep -E '^(amdgpu|ifoe)' | tr '\n' ' ')"
echo "UALink: $(cat /sys/class/drm/card*/device/ualink/accel_state 2>/dev/null | tr '\n' ' ')"
echo "KFD holders now: $(ls /sys/class/kfd/kfd/proc | wc -l)"
if [ "$(sudo -n docker inspect -f '{{.State.Running}}' $CTR 2>&1)" != true ]; then
  sudo -n docker start $CTR || { echo "ABORT: docker start $CTR failed"; echo "===DONE $(date -Is)"; exit 3; }
fi
sudo -n docker exec $CTR ls -la /dev/kfd || { echo "ABORT: no /dev/kfd in $CTR"; echo "===DONE $(date -Is)"; exit 3; }
sudo -n docker exec $CTR md5sum /cx/_cx_chain.sh /cx/cx_gemm2.hip /cx/cx_stage2.hip
sudo -n docker exec -e WAIT="${WAIT:-21600}" -e CX_STRESS="${CX_STRESS:-3}" $CTR bash /cx/_cx_chain.sh
echo "chain rc=$? at +$(el)s"
echo "===DONE $(date -Is)"
