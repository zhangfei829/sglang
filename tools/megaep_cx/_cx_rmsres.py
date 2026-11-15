#!/usr/bin/env python3
# The non-MoE work of one layer of AITER's bench_mega_moe.py, alone: its _rmsnorm(x) (fp32 math, no gain) and the
# residual x + y, on [T, 7168] bf16, 4 layers chained in one CUDA graph as the bench captures them (layers 4).
# Prints the per-layer time (graph replays timed by events, median of 20). argv: token counts per rank.
import sys

import torch

H, LAYERS, REPS = 7168, 4, 20


def rmsnorm(x, eps=1e-6):
    xf = x.float()
    n = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return n.to(x.dtype)


for T in [int(a) for a in sys.argv[1:]]:
    x0 = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    ys = [torch.randn(T, H, device="cuda", dtype=torch.bfloat16) for _ in range(LAYERS)]
    xns = []

    def chain():
        x = x0
        xns.clear()
        for i in range(LAYERS):
            xns.append(rmsnorm(x))  # the MoE input; the MoE output is ys[i]
            x = x + ys[i]
        return x

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            chain()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = chain()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / LAYERS)
    ts.sort()
    print(f"T {T}: RMSNorm + residual per layer: median {ts[REPS // 2]:.1f} us, min {ts[0]:.1f}, max {ts[-1]:.1f} "
          f"(graph of {LAYERS} layers, {REPS} replays)")
    del x0, ys, out, g
    xns.clear()
    torch.cuda.empty_cache()
print("===RMSRES_DONE")
