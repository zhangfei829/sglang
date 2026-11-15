# In fizhang-cx: a copy of AITER's bench_mega_moe.py (benchmark harness only; AITER's library is untouched) whose device
# pipeline can drop the per-layer RMSNorm (CX_AINORM=0: the MoE gets x itself) and the residual add (CX_AIRES=0: the
# layer returns the MoE output). Both default to 1, which is the original line. argv: SRC DST
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
subs = [
    ("        xn = _rmsnorm(x)  # keep the quantized activations in range across 61 layers\n",
     "        xn = x if os.environ.get(\"CX_AINORM\", \"1\") == \"0\" else _rmsnorm(x)  # CX_AINN\n"),
    ("        return x + y  # residual\n",
     "        return y if os.environ.get(\"CX_AIRES\", \"1\") == \"0\" else x + y  # CX_AINN\n"),
]
for a, b in subs:
    n = s.count(a)
    if n != 1:
        print(f"ABORT: {n} matches of {a.strip()!r}")
        sys.exit(1)
    s = s.replace(a, b)
open(dst, "w").write(s)
print("src md5", hashlib.md5(open(src, "rb").read()).hexdigest()[:8], "dst md5",
      hashlib.md5(open(dst, "rb").read()).hexdigest()[:8])
for i, l in enumerate(s.splitlines(), 1):
    if "CX_AINN" in l or "profile_table" in l and "add_argument" in l:
        print(i, l.strip())
print("===AINN_DONE")
