#!/usr/bin/env python3
# Kernel trace of cx_stage2 with CX_PROF=1 (rocprofv3 --kernel-trace, csv), directory in argv[1]: per GPU, the last 16
# stage-2 iterations (g2p, then combine6s or combine6): mean kernel times, the gaps between them, the iteration period.
import collections
import csv
import glob
import sys

fs = glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
if not fs:
    print("ABORT: no kernel_trace.csv under", sys.argv[1])
    sys.exit(1)
by = collections.defaultdict(list)
with open(fs[0]) as fh:
    for r in csv.DictReader(fh):
        n = r["Kernel_Name"]
        k = "g" if "g2p" in n else "c" if "combine6" in n else None
        if k:
            by[r["Agent_Id"]].append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), k))
if len(by) != 4:
    print("ABORT: kernels on", len(by), "agents, want 4")
    sys.exit(1)


def mean_us(v):
    return sum(v) / len(v) / 1e3


tot = collections.defaultdict(list)
G, C = {}, {}
for ag in sorted(by):
    ks = sorted(by[ag])[-32:]
    if len(ks) < 32 or any(ks[i][2] != "gc"[i % 2] for i in range(32)):
        print("ABORT: agent", ag, "trace is not 16 g2p / combine pairs:", "".join(k[2] for k in ks))
        sys.exit(1)
    g, c = ks[0::2], ks[1::2]
    G[ag], C[ag] = g, c
    row = {
        "GEMM2": mean_us([e - s for s, e, _ in g]),
        "gap1": mean_us([c[i][0] - g[i][1] for i in range(16)]),
        "combine+wait": mean_us([e - s for s, e, _ in c]),
        "gap2": mean_us([g[i + 1][0] - c[i][1] for i in range(15)]),
        "period": mean_us([g[i + 1][0] - g[i][0] for i in range(15)]),
    }
    for k, v in row.items():
        tot[k].append(v)
    print(f"agent {ag}: " + " | ".join(f"{k} {v:.1f}" for k, v in row.items()) + " us")
print("mean of 4: " + " | ".join(f"{k} {sum(v) / 4:.1f}" for k, v in tot.items()) + " us")
# across the GPUs (the trace timestamps share one clock): iteration i ends its GEMM2s at last[i]; a combine that
# starts earlier waits for it, and what it takes after last[i] is the flag latency plus the combine itself
last = [max(G[ag][i][1] for ag in G) for i in range(16)]
first = [min(G[ag][i][1] for ag in G) for i in range(16)]
print("GEMM2 end spread over the GPUs %.1f us; GEMM2 start spread %.1f us" % (
    mean_us([last[i] - first[i] for i in range(16)]),
    mean_us([max(G[ag][i][0] for ag in G) - min(G[ag][i][0] for ag in G) for i in range(16)])))
for ag in sorted(G):
    print("agent %s: combine starts %.1f us before the last GEMM2 end, ends %.1f us after it" % (
        ag, mean_us([last[i] - C[ag][i][0] for i in range(16)]), mean_us([C[ag][i][1] - last[i] for i in range(16)])))
slow = [max(G, key=lambda ag: G[ag][i][1]) for i in range(16)]
print("the GPU whose GEMM2 ends last: gap1 %.1f us, combine %.1f us, combine ends %.1f us after its GEMM2" % (
    mean_us([C[slow[i]][i][0] - G[slow[i]][i][1] for i in range(16)]),
    mean_us([C[slow[i]][i][1] - C[slow[i]][i][0] for i in range(16)]),
    mean_us([C[slow[i]][i][1] - G[slow[i]][i][1] for i in range(16)])))
print("===KTRACE_DONE")
