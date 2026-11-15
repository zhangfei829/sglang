#!/bin/bash
# Host, read-only: git blob hash of the raw files in /data/fizhang-cx (as _cx_run.sh's FILES check computes it) and
# sizes, the binaries the chain needs, and the state of the fizhang-cx container.
cd /data/fizhang-cx || exit 1
for f in cx_gemm1.hip cx_gemm2.hip cx_stage2.hip cx_layer.hip cx_p2p.hip _cx_chain.sh _cx_run.sh _cx_quietrun.sh \
  _cx_p2p.sh _cx_lyshow.sh _cx_normcost.py _cx_aiter.sh _cx_isaflat.sh _cx_q21.sh _cx_wait.sh _cx_ailog.sh; do
  if [ -f "$f" ]; then
    echo "$f $(git hash-object --no-filters "$f" | cut -c1-8) $(stat -c '%s %y' "$f" | cut -c1-30)"
  else
    echo "$f missing"
  fi
done
ls -la k/cx_gemm1 k/cx_gemm1.hip k/cx_gemm2 k/cx_stage2 kl/cx_layer 2>&1 | cut -c1-120
sudo -n docker ps -a --filter name=fizhang-cx --format '{{.Names}} | {{.Status}} | {{.Image}}' 2>&1
echo "===HASHCHK_DONE $(date -Is)"
