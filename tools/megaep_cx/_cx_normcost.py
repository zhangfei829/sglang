# In fizhang-cx, one GPU: what AITER's bench_mega_moe.py puts around its MoE call in each layer -- RMSNorm of the layer
# input (fp32 upcast, x * rsqrt(mean(x^2) + eps), back to bf16) and the residual add -- timed the way that bench times
# a layer: LAYERS layers in one CUDA graph, host wall clock of a replay plus sync, median of 5 replays after 5 warm-up
# ones, divided by LAYERS. Subtracting it from the bench's per_layer_us leaves its MoE part (and its graph launch).
# _cx_normcost.py [T ...]
import sys
import time

import torch

H = 7168
LAYERS = 4


def rms(x, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def chain(x, y):
    xn = None
    for _ in range(LAYERS):
        xn = rms(x)
        x = x + y
    return x, xn


for T in [int(a) for a in sys.argv[1:]] or [512, 1024, 2048, 4096, 8192, 16384]:
    x0 = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)  # stands in for the MoE output
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            chain(x0, y)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = chain(x0, y)
    torch.cuda.synchronize()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    print(f"T {T}: rmsnorm + residual {ts[2] / LAYERS:.1f} us a layer (min {ts[0] / LAYERS:.1f}; "
          f"{LAYERS} layers a graph, median of 5 replays)")
    del g, out, x0, y
    torch.cuda.empty_cache()
print("===NORMCOST_DONE")
