#!/usr/bin/env python3
# Kernel trace of cx_layer with CX_PROF=1 (rocprofv3 --kernel-trace, csv), directory in argv[1]: per GPU, the last 16
# of the back-to-back layers. Each stage's kernel times (GEMM1: first start to last end of its kernels, which run on
# up to 4 streams at once), the gaps between the stages, one layer's span and the layer period.
import collections
import csv
import glob
import sys

fs = glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
if not fs:
    print("ABORT: no kernel_trace.csv under", sys.argv[1])
    sys.exit(1)
KIND = (("qdisp", "q"), ("djoin", "j"), ("xsxp", "p"), ("xsxu", "u"), ("xsx", "x"), ("g1k", "1"), ("g1four", "1"),
        ("g1three", "1"), ("g2p", "2"), ("combine6", "c"), ("sigk", "s"), ("waitk", "w"))
by = collections.defaultdict(list)
with open(fs[0]) as fh:
    for r in csv.DictReader(fh):
        n = r["Kernel_Name"]
        k = next((c for s, c in KIND if s in n), None)
        if k:
            by[r["Agent_Id"]].append((int(r["Dispatch_Id"]), int(r["Start_Timestamp"]), int(r["End_Timestamp"]), k,
                                      r["Queue_Id"]))
# kernels in launch order (a timestamp may be off by a few us: once a kernel started before the one before it on its
# queue had ended); inversions = such pairs, which a queue's barrier rules out
inv = 0
for ag in by:
    by[ag].sort()
    last = {}
    for d, s, e, k, q in by[ag]:
        if q in last and s < last[q]:
            inv += 1
        last[q] = e
    by[ag] = [(s, e, k, q) for d, s, e, k, q in by[ag]]
if len(by) != 4:
    print("ABORT: kernels on", len(by), "agents, want 4")
    sys.exit(1)

N = 16


def us(v):
    return sum(v) / len(v) / 1e3


tot = collections.defaultdict(list)
ends = {}  # agent: per layer (first dispatch start, GEMM2 end, combine start, combine end), ns
for ag in sorted(by):
    ks = by[ag]
    qs = [i for i, k in enumerate(ks) if k[2] == "q"]
    if len(qs) < N + 1:
        print("ABORT: agent", ag, "has", len(qs), "dispatches, want at least", N + 1)
        sys.exit(1)
    its = [ks[qs[i]:qs[i + 1] if i + 1 < len(qs) else len(ks)] for i in range(len(qs) - N, len(qs))]
    rows = collections.defaultdict(list)
    worst = None  # (GEMM1 span, layer, the dispatch end, the GEMM1 and fork / join kernels)
    for i, it in enumerate(its):
        xu = [k for k in it if k[2] == "u"]  # CX_GPLAN: xsxu, on a stream of its own beside GEMM1
        sw = [k for k in it if k[2] in "sw"]  # CX_G1FLAG: the fork / join kernels (sigk, waitk) around GEMM1
        it = [k for k in it if k[2] not in "usw"]
        kinds = "".join(k[2] for k in it)
        nd = len(kinds) - len(kinds.lstrip("qjpx"))  # the dispatch's kernels (CX_GPLAN: xsxp, with or without djoing)
        n1 = kinds.count("1")
        bar = kinds.endswith("j2c")  # CX_G1BAR: a djoin between GEMM1 and GEMM2
        want = kinds[:nd] + "1" * n1 + ("j" if bar else "") + "2c"
        if kinds != want or not 1 <= n1 <= 4:
            print("ABORT: agent", ag, "layer", i, "kernels", kinds)
            sys.exit(1)
        d = it[:nd]
        g1 = it[nd:nd + n1]
        g2, c = it[-2], it[-1]
        d_end, g1_s, g1_e = d[-1][1], min(k[0] for k in g1), max(k[1] for k in g1)
        b_end = it[nd + n1][1] if bar else g1_e

        def dur(ch):
            return sum(k[1] - k[0] for k in d if k[2] == ch)

        row = {
            "qdisp": dur("q"),
            "djoin": dur("j"),
            "xsxp": dur("p"),
            "xsx": dur("x"),
            "dispatch span": d_end - d[0][0],
            "gap to GEMM1": g1_s - d_end,
            "GEMM1 span": g1_e - g1_s,
            "GEMM1 barrier": b_end - g1_e,
            "gap to GEMM2": g2[0] - b_end,
            "GEMM2": g2[1] - g2[0],
            "gap to combine": c[0] - g2[1],
            "combine+wait": c[1] - c[0],
            "layer span": c[1] - d[0][0],
        }
        if xu:
            row["xsxu start after GEMM1 start"] = min(k[0] for k in xu) - g1_s
            row["xsxu"] = sum(k[1] - k[0] for k in xu)
            row["xsxu end before GEMM1 end"] = g1_e - max(k[1] for k in xu)
        if i + 1 < len(its):
            row["period"] = its[i + 1][0][0] - d[0][0]
        # GEMM1 phase: the dispatch's end to the end of the last GEMM1 or fork / join kernel (a join that sees its flags
        # late shows here, not in the GEMM1 span)
        ph = sorted(g1 + [k for k in sw if k[1] > d[0][0]])
        phase = max(k[1] for k in ph) - d_end
        for k, v in row.items():
            rows[k].append(v)
        rows["GEMM1 phase"].append(phase)
        ends.setdefault(ag, []).append((d[0][0], g2[1], c[0], c[1]))
        if worst is None or phase > worst[0]:
            worst = (phase, i, d_end, ph)
    line = {k: us(v) for k, v in rows.items() if k != "GEMM1 phase"}
    for k, v in line.items():
        tot[k].append(v)
    print(f"agent {ag}: " + " | ".join(f"{k} {v:.1f}" for k, v in line.items()) + " us")
    print(f"agent {ag} GEMM1 phase of each layer: " + " ".join(f"{v / 1e3:.0f}" for v in rows["GEMM1 phase"]) + " us")
    # the slowest phase's GEMM1 kernels (1) and fork / join kernels (s, w): kind@queue start..end, us after the
    # dispatch's last kernel ended
    sp, li, de, ks1 = worst
    print(f"agent {ag} slowest GEMM1 (layer {li}, {sp / 1e3:.1f} us): " +
          " ".join(f"{k[2]}@{k[3]} {(k[0] - de) / 1e3:.1f}..{(k[1] - de) / 1e3:.1f}" for k in ks1))
print("mean of 4: " + " | ".join(f"{k} {sum(v) / 4:.1f}" for k, v in tot.items()) + " us")
# across the ranks, layer by layer (the timestamps share one clock): how much later the last rank's GEMM2 ended than
# this rank's, and this rank's combine end after the last rank's GEMM2 end; the dispatch start after the first rank's
ags = sorted(ends)
for ag in ags:
    w, a, s = [], [], []
    for i, (d0, g2e, cs, ce) in enumerate(ends[ag]):
        last = max(ends[x][i][1] for x in ags)
        w.append(last - g2e)
        a.append(ce - last)
        s.append(d0 - min(ends[x][i][0] for x in ags))
    print(f"agent {ag} across ranks: last GEMM2 end after this one's {us(w):.1f} | combine end after the last GEMM2 end "
          f"{us(a):.1f} | dispatch start after the first rank's {us(s):.1f} us")
print("timestamp inversions on a queue:", inv)
print("===LYTRACE_DONE")
