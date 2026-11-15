#!/usr/bin/env python3
# Read-only: the kernel profile rows AITER's bench_mega_moe.py printed into its own log ("mega_moe kernel profile ["
# JSON lines), per kernel: calls, total and per-call device time, and the time per layer (total / (replays x layers)).
# argv: log files
import json
import sys

DENOM = 12  # the profile pass: 3 graph replays x 4 layers

for f in sys.argv[1:]:
    print("===", f)
    with open(f) as fh:
        for line in fh:
            if not line.startswith("{"):
                continue
            j = json.loads(line)
            if not j.get("name", "").startswith("mega_moe kernel profile ["):
                continue
            print("table:", j["name"], "rows", len(j["rows"]))
            rows = sorted(j["rows"], key=lambda r: -r["avg_us"] * r["calls"])
            for r in rows[:40]:
                print(f"  {r['avg_us'] * r['calls'] / DENOM:9.1f} us/layer  calls {r['calls']:>5}  avg {r['avg_us']:9.1f}  "
                      f"{r['kernel'][:140]}")
print("===AIKERN_DONE")
