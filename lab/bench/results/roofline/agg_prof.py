#!/usr/bin/env python3
"""Aggregate MOMETAL_QWEN4_PROFILE lines: mean per-stage GPU ms grouped by (kind, M)."""
import re, sys, collections, json

pat = re.compile(r"\[qwen4 profile( verify)?\] (?:M=)?(\d+)(?: tokens)?, GPU ms: (.*?) \| sum ([0-9.]+)(?: \| uniq ([0-9.]+))?(?: \| moe_router ([0-9.]+) moe_gu ([0-9.]+))?")
groups = collections.defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path, errors="replace"):
        m = pat.search(line)
        if not m:
            continue
        kind = "verify" if m.group(1) else "fwd"
        M = int(m.group(2))
        stages = dict(re.findall(r"([a-z]+(?: [a-z]+)?) ([0-9.]+)", m.group(3)))
        stages = {k: float(v) for k, v in stages.items()}
        stages["sum"] = float(m.group(4))
        if m.group(5) is not None:
            stages["uniq"] = float(m.group(5))
        if m.group(6) is not None:
            stages["moe_router"] = float(m.group(6)); stages["moe_gu"] = float(m.group(7))
            stages["moe_down"] = stages["moe"] - stages["moe_router"] - stages["moe_gu"]
        groups[(kind, M)].append(stages)

out = {}
for (kind, M), rows in sorted(groups.items()):
    if kind == "fwd" and M > 32:
        continue
    rows_use = rows[2:] if len(rows) > 6 else rows  # drop warmup
    keys = rows_use[0].keys()
    mean = {k: sum(r[k] for r in rows_use) / len(rows_use) for k in keys}
    out[f"{kind}_M{M}"] = {"n": len(rows_use), **{k: round(v, 3) for k, v in mean.items()}}
    print(f"{kind:6s} M={M:2d} n={len(rows_use):3d} " + " ".join(f"{k}={v:.3f}" for k, v in mean.items() if v > 0.0005))
if "--json" in sys.argv[-1:]:
    pass
json.dump(out, open("/dev/stderr", "w"), indent=1) if False else None
