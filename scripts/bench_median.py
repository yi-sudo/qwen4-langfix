"""Median of bench3 rounds: python bench_median.py bench_sgl_off.txt [more.txt ...]
Each file holds the spec_bench_n.py lines of 3 rounds (N=1 and N=10). Single = the '單一' (one request at a time) rate of
the N=1 runs; 10 concurrent = the total rate of the N=10 runs. Code and chat separately."""
import re, sys, statistics as st
for f in sys.argv[1:]:
    v = {}
    for l in open(f):
        m = re.match(r"\[\S+_n(\d+)_r\d\] (\S+): 單一 ([\d.]+) tok/s \| \d+ 並行合計 ([\d.]+) tok/s", l.strip())
        if not m: continue
        n, kind, single, conc = int(m[1]), m[2], float(m[3]), float(m[4])
        if n == 1: v.setdefault((kind, "single"), []).append(single)
        else: v.setdefault((kind, "10 concurrent"), []).append(conc)
    print(f, "  ".join(f"{k[0]} {k[1]}: {st.median(x):.0f} ({len(x)} rounds)" for k, x in sorted(v.items())))
