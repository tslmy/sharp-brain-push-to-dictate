"""Per-function totals from a trace.sh .tb file.
usage: agg.py <armel-binary> <prefix.tb> [rows]"""
import bisect, subprocess, sys

binp, tb = sys.argv[1], sys.argv[2]
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 25
nm = subprocess.run(["arm-linux-gnueabi-nm", "-n", "--defined-only", binp], capture_output=True, text=True).stdout
syms = [(int(p[0], 16), p[2]) for p in (l.split() for l in nm.splitlines()) if len(p) == 3 and p[1] in "tTwW"]
addrs = [a for a, _ in syms]
agg, tot = {}, 0.0
for line in open(tb):
    pc, hc, _n, ex = line.split()
    c = int(hc) * int(ex) / 2
    i = bisect.bisect_right(addrs, int(pc, 16)) - 1
    name = syms[i][1] if i >= 0 else "?"
    agg[name] = agg.get(name, 0) + c
    tot += c
for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:rows]:
    print(f"{v / 1e6:10.1f}M {100 * v / tot:5.1f}%  {k}")
print(f"total {tot / 1e6:.1f}M cycles (no memory stalls) = {tot / 454e6:.2f} s at 454 MHz")
