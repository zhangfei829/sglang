#!/usr/bin/env python3
# One AITER bench_mega_moe.py log (argv[1]): every row of the profile pass with its per-layer time and the group
# _cx_aisplit.py puts it in (other = counted as the bench's RMSNorm + residual; hip = skipped), largest first
import json
import sys

DENOM = 12  # as in _cx_aisplit.py: 3 graph replays x 4 layers


def group(name):  # as in _cx_aisplit.py
    if name.startswith("hip"):
        return "hip"
    if "mxfp4_tdm" in name:
        return "GEMM1" if "K7168" in name else "GEMM2+scatter" if "K3072" in name else "other"
    for key, g in (("ep_dispatch", "dispatch"), ("tdm_compact_plan", "plan"), ("ep_combine_fused_sync", "sync"),
                   ("ep_combine_fused", "combine"), ("dynamic_per_group_scaled_quant", "quant")):
        if key in name:
            return g
    return "other"


prof = None
with open(sys.argv[1]) as fh:
    for line in fh:
        if line.startswith("{"):
            j = json.loads(line)
            if j.get("name", "").startswith("mega_moe kernel profile ["):
                prof = j["rows"]
if prof is None:
    print("ABORT: no kernel profile in", sys.argv[1])
    sys.exit(1)
rows = []
for r in prof:
    us = r["avg_us"] * r["calls"] / DENOM
    rows.append((us, r["calls"], r["avg_us"], group(r["kernel"]), r["kernel"][:150]))
for us, calls, avg, g, name in sorted(rows, reverse=True):
    print(f"{us:8.2f} us/layer  calls {calls:6.1f}  avg {avg:8.2f}  {g:14s} {name}")
print("===AIOTHER_DONE")
