#!/bin/bash
# Host side (root): create our container fizhang-cx with /data/fizhang-cx bind-mounted at /cx, then start the
# in-container setup (/cx/_cx_ctr_setup.sh) in the background (log: /data/fizhang-cx/setup.log). Launches no GPU kernels.
set -uo pipefail
C=fizhang-cx; W=/data/fizhang-cx
IMG=${IMG:-rocm/fw-bringup-mlperf:gfx1250-atom-20261109-dsv41}
mkdir -p $W
cp /tmp/_cx_ctr_setup.sh $W/_cx_ctr_setup.sh
sed -i 's/\x0d//' $W/_cx_ctr_setup.sh
if ! docker inspect $C >/dev/null 2>&1; then
  docker run -d --name $C --network host --ipc host --privileged --shm-size 64g \
    --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit core=0 \
    -v $W:/cx -w /cx --entrypoint sleep $IMG infinity
fi
docker start $C >/dev/null
docker ps --filter name=$C --format '{{.Names}} {{.Status}} {{.Image}}'
docker exec $C bash -c 'which hipcc; hipcc --version 2>&1 | grep -i -m1 "HIP version"'
setsid nohup docker exec $C bash /cx/_cx_ctr_setup.sh > $W/setup.log 2>&1 < /dev/null &
echo "===DONE $(date -Is)"
