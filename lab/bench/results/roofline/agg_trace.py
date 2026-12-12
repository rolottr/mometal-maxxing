#!/usr/bin/env python3
"""Aggregate MOMETAL_QWEN4_MTP_TRACE '[dflash] pos' lines by verify M=k+1."""
import re, sys, collections

pat = re.compile(r"\[dflash\] pos (\d+) k (\d+) accepted (\d+)(.*?)\| draft wall ([0-9.]+) gpu ([0-9.]+) \| verify wall ([0-9.]+) gpu ([0-9.]+) enc ([0-9.]+)")
for path in sys.argv[1:]:
    g = collections.defaultdict(list)
    for line in open(path, errors="replace"):
        m = pat.search(line)
        if not m:
            continue
        k = int(m.group(2)); acc = int(m.group(3)); tag = "pld" if "pld" in m.group(4) else ("hyb" if "hybrid" in m.group(4) else "df")
        g[(k + 1, tag)].append((acc, *map(float, m.group(5, 6, 7, 8, 9))))
    print(f"== {path}")
    tot_rounds = sum(len(v) for v in g.values())
    for (M, tag), rows in sorted(g.items()):
        rows = rows[1:] if len(rows) > 3 else rows
        n = len(rows)
        avg = [sum(r[i] for r in rows) / n for i in range(6)]
        print(f"  M={M:2d} {tag:3s} n={n:3d} acc={avg[0]:.2f} draft_wall={avg[1]:.3f} draft_gpu={avg[2]:.3f} verify_wall={avg[3]:.3f} verify_gpu={avg[4]:.3f} enc={avg[5]:.3f} host_gap={avg[3]-avg[4]:.3f}")
    print(f"  rounds={tot_rounds}")
