#!/usr/bin/env python3
# The last argv[3] (default 12) kernels of agent argv[2] in the kernel trace under argv[1], in start order:
# name, start and end relative to the first, duration (us), queue
import csv
import glob
import sys

fs = glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
if not fs:
    print("ABORT: no kernel_trace.csv under", sys.argv[1])
    sys.exit(1)
ag, n = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12
ks = []
with open(fs[0]) as fh:
    for r in csv.DictReader(fh):
        if r["Agent_Id"].endswith(ag):
            ks.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"][:40], r.get("Queue_Id", "?")))
ks.sort()
ks = ks[-n:]
t0 = ks[0][0]
for s, e, nm, q in ks:
    print(f"{(s - t0) / 1e3:10.3f} {(e - t0) / 1e3:10.3f} {(e - s) / 1e3:8.3f}  q{q}  {nm}")
print("===KTDUMP_DONE")
