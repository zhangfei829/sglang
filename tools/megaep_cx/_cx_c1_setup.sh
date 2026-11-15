#!/bin/bash
# C-rack host (root): install the files uploaded to /tmp/cx into /data/fizhang-cx (CRs stripped), print the sources' git
# hashes, create our container fizhang-cx (/data/fizhang-cx bind-mounted at /cx) if absent, print its hipcc.
# Launches no GPU kernels.
set -uo pipefail
C=fizhang-cx; W=/data/fizhang-cx
IMG=${IMG:-rocm/fw-bringup:gfx1250-atom-k3-20261113}
mkdir -p $W/k $W/kl $W/runs || exit 1
cd /tmp/cx || exit 1
for f in *; do
  [ -f "$f" ] || continue
  sed -i 's/\x0d//' "$f"
  cp "$f" $W/"$f"
done
cd $W || exit 1
for f in cx_layer.hip cx_gemm1.hip cx_gemm2.hip cx_stage2.hip; do
  echo "$f $(git hash-object --no-filters $f | cut -c1-8) $(wc -l < $f) lines"
done
cp cx_gemm1.hip cx_gemm2.hip cx_stage2.hip k/
md5sum _cx_*.sh
if ! docker inspect $C >/dev/null 2>&1; then
  docker run -d --name $C --network host --ipc host --privileged --shm-size 64g \
    --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit core=0 \
    -v $W:/cx -w /cx --entrypoint sleep $IMG infinity
fi
docker start $C >/dev/null
docker ps --filter name=$C --format '{{.Names}} {{.Status}} {{.Image}}'
docker exec $C bash -c 'which hipcc; hipcc --version 2>&1 | grep -i -m1 "HIP version"; ls /cx /cx/k'
echo "===C1SETUP_DONE $(date -Is)"
