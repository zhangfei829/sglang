#!/usr/bin/env python3
# AITER bench_mega_moe.py logs (argv: run dirs): per size, the profile pass's per-layer kernel time split into the
# MoE op's own kernels (by stage) and the bench's RMSNorm + residual around it, next to the timed per_layer_us.
import glob
import json
import sys

DENOM = 12  # profile pass: 3 graph replays x 4 layers; a kernel run once a layer has calls == 12


def group(name):
    if "mxfp4_tdm" in name:
        return "GEMM1" if "K7168" in name else "GEMM2+scatter" if "K3072" in name else None
    for key, g in (("ep_dispatch", "dispatch"), ("tdm_compact_plan", "plan"), ("ep_combine_fused_sync", "sync"),
                   ("ep_combine_fused", "combine"), ("dynamic_per_group_scaled_quant", "quant")):
        if key in name:
            return g
    return None


out = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/ai_*_r*.log")):
        prof = summ = None
        with open(f) as fh:
            for line in fh:
                if not line.startswith("{"):
                    continue
                j = json.loads(line)
                if j.get("name", "").startswith("mega_moe kernel profile ["):
                    prof = j["rows"]
                elif j.get("name") == "mega_moe summary":
                    summ = j["rows"][0]
        if prof is None or summ is None:
            print("ABORT:", f, "has no kernel profile or summary")
            sys.exit(1)
        g = {}
        other = 0.0
        for r in prof:
            if r["kernel"].startswith("hip"):
                continue
            us = r["avg_us"] * r["calls"] / DENOM
            k = group(r["kernel"])
            if k is None:
                other += us
            else:
                g[k] = g.get(k, 0.0) + us
        moe = sum(g.values())
        out.append((summ["tokens_per_rank"], f, g, moe, other, summ["per_layer_us"]))
for t, f, g, moe, other, pl in sorted(out):
    st1 = g.get("GEMM1", 0) + g.get("dispatch", 0) + g.get("plan", 0) + g.get("quant", 0)
    st2 = g.get("GEMM2+scatter", 0) + g.get("sync", 0) + g.get("combine", 0)
    print(f"T {t}: MoE kernels {moe:.1f} (stage 1 {st1:.1f}: " +
          ", ".join(f"{k} {g[k]:.1f}" for k in ("quant", "dispatch", "plan", "GEMM1") if k in g) +
          f"; stage 2 {st2:.1f}: " + ", ".join(f"{k} {g[k]:.1f}" for k in ("GEMM2+scatter", "sync", "combine") if k in g) +
          f") | RMSNorm + residual {other:.1f} | timed per_layer {pl:.1f} - RMSNorm + residual = {pl - other:.1f} us"
          f" [{f}]")
print("===AISPLIT_DONE")
