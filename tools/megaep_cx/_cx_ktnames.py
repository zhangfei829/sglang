#!/usr/bin/env python3
# Kernel trace (rocprofv3 --kernel-trace csv) under argv[1]: the kernel names of one agent (argv[2], default the
# first) with their counts, then its kernels in launch order from launch argv[3] (default 0), argv[4] of them
# (default 60): dispatch id, queue, start and end in us after the first listed start, duration, name
import collections
import csv
import glob
import sys

fs = glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
if not fs:
    print("ABORT: no kernel_trace.csv under", sys.argv[1])
    sys.exit(1)
rows = collections.defaultdict(list)
with open(fs[0]) as fh:
    for r in csv.DictReader(fh):
        rows[r["Agent_Id"]].append((int(r["Dispatch_Id"]), r["Queue_Id"], int(r["Start_Timestamp"]),
                                    int(r["End_Timestamp"]), r["Kernel_Name"]))
ag = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else sorted(rows)[0]
ks = sorted(rows[ag])
print("agents:", " | ".join(f"{a}: {len(v)} kernels" for a, v in sorted(rows.items())))
print(f"{ag}: kernel names")
for n, c in collections.Counter(k[4] for k in ks).most_common():
    print(f"  {c:5d} {n[:110]}")
a0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
nk = int(sys.argv[4]) if len(sys.argv) > 4 else 60
sel = ks[a0:a0 + nk]
t0 = min(k[2] for k in sel)
print(f"{ag}: launches {a0} .. {a0 + len(sel) - 1} (us after {t0})")
for d, q, s, e, n in sel:
    print(f"  {d:7d} q{q:>4} {(s - t0) / 1e3:9.1f} {(e - t0) / 1e3:9.1f} {(e - s) / 1e3:8.1f}  {n[:70]}")
print("===KTNAMES_DONE")
