#!/usr/bin/env python3
# Raw kernel timeline of one GPU from a rocprofv3 kernel trace: argv[1] = directory holding *kernel_trace.csv,
# argv[2] = agent index in sorted order (default 0), argv[3] = first kernel to print (dispatch order, default: a
# window starting 3 layers before the end), argv[4] = count (default 40). Each line: dispatch id, queue, start and end
# (us from the window's first start), duration, the gap since the latest end of any earlier kernel, name.
import csv
import glob
import sys

fs = glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
if not fs:
    print("ABORT: no kernel_trace.csv under", sys.argv[1])
    sys.exit(1)
rows = {}
with open(fs[0]) as fh:
    for r in csv.DictReader(fh):
        rows.setdefault(r["Agent_Id"], []).append(
            (int(r["Dispatch_Id"]), int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Queue_Id"],
             r["Kernel_Name"]))
ags = sorted(rows)
print("agents", " ".join(f"{a}:{len(rows[a])}" for a in ags), "file", fs[0])
ag = ags[int(sys.argv[2]) if len(sys.argv) > 2 else 0]
ks = sorted(rows[ag])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 40
first = int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) >= 0 else max(0, len(ks) - n - 10)
win = ks[first:first + n]
t0 = min(s for _, s, _, _, _ in win)
last_end = None
for d, s, e, q, nm in win:
    gap = (s - last_end) / 1000 if last_end is not None else 0.0
    short = nm.split("(")[0][:70]
    print(f"{d:7d} q{q[-3:]:>3} {(s - t0) / 1000:9.1f} {(e - t0) / 1000:9.1f} {(e - s) / 1000:8.1f} gap {gap:7.1f}  {short}")
    last_end = e if last_end is None else max(last_end, e)
print("===RAWTL_DONE")
