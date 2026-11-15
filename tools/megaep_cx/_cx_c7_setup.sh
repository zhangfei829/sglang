#!/bin/bash
# C7 host (root): unpack the work dir carried from C1 (/data/fz_pack.tgz, md5 checked), create our container fizhang-cx
# (/data/fizhang-cx bind-mounted at /cx) as on C1, print its hipcc and the sources' hashes. Launches no GPU kernels.
set -uo pipefail
C=fizhang-cx; W=/data/fizhang-cx
IMG=rocm/fw-bringup:gfx1250-atom-k3-20261113
m=$(md5sum /data/fz_pack.tgz | cut -c1-32)
[ "$m" = 854a0cfeccdeb90224b4dd4b5576418e ] || { echo "ABORT: pack md5 $m"; exit 1; }
if [ -e $W ]; then echo "ABORT: $W exists already"; exit 1; fi
tar xzf /data/fz_pack.tgz -C /data || { echo "ABORT: untar failed"; exit 1; }
mkdir -p $W/runs || exit 1
cd $W || exit 1
for f in cx_layer.hip cx_gemm1.hip cx_gemm2.hip cx_stage2.hip cx_p2p.hip kh/a/cx_layer.hip; do
  echo "$f $(git hash-object --no-filters $f | cut -c1-8)"
done
if ! docker inspect $C >/dev/null 2>&1; then
  docker run -d --name $C --network host --ipc host --privileged --shm-size 64g \
    --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 --ulimit core=0 \
    -v $W:/cx -w /cx --entrypoint sleep $IMG infinity
fi
docker start $C >/dev/null
docker ps --filter name=$C --format '{{.Names}} {{.Status}} {{.Image}}'
docker exec $C bash -c 'which hipcc; hipcc --version 2>&1 | grep -i -m1 "HIP version"; ls /app/aiter >/dev/null && echo aiter-ok; ls /cx | wc -l'
echo "===C7SETUP_DONE $(date -Is)"
