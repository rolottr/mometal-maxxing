#!/usr/bin/env python3
"""Build the per-subsystem roofline table from profiled stage means, normalized to unprofiled GPU totals."""
import json

BW = 468.7  # GiB/s sustained read (m4max_bw_probe.json)
MiB = 1 / 1024.0  # GiB per MiB
CUT_US = 5.8e-3   # ms of launch floor per profile command-buffer cut (measured at M=1)

# Profiled means (agg_prof.py on m1_prof_split.txt / df_prof2_split.txt / copy_prof2.txt)
prof = {
    1:  dict(ple=0.047, mix=1.674, gdn=2.081, attn=0.813, moe_router=0.296, moe_gu=1.209, moe_down=0.776, head=1.204, uniq=8.0),
    8:  dict(ple=0.068, mix=2.123, gdn=3.232, attn=1.325, moe_router=0.484, moe_gu=4.655, moe_down=2.847, head=1.270, uniq=31.67),
    16: dict(ple=0.101, mix=3.310, gdn=5.589, attn=2.571, moe_router=0.719, moe_gu=8.445, moe_down=5.189, head=1.744, uniq=50.63, commit=0.147),
}
cuts = dict(ple=1, mix=80, gdn=30, attn=10, moe_router=40, moe_gu=40, moe_down=40, head=1, commit=1)
# Unprofiled GPU totals (MOMETAL_MTL4_FEEDBACK=1 / trace): M=1 bench min/avg, M=8 dyn trace, M=16 copy trace
unprof_gpu = {1: 6.70, 8: 13.12, 16: 21.77}
wall = {1: 7.01, 8: 13.29 + 1.165, 16: 21.97}

def bytes_gib(M, uniq, ctx):
    e_gu, e_dn = 1.25, 0.625  # MiB per routed expert (g32, 5.0 bpw)
    b = {}
    if M == 1:
        b["moe_router"] = 12.5 * MiB
        b["moe_gu"] = 9 * e_gu * 40 * MiB          # 8 routed + shared gate/up
        b["moe_down"] = 9 * e_dn * 40 * MiB
    else:
        b["moe_router"] = (12.5 + 50.0) * MiB      # router + shared gate/up
        b["moe_gu"] = uniq * e_gu * 40 * MiB       # unique-expert floor
        b["moe_down"] = (uniq + 1) * e_dn * 40 * MiB
    b["mix"] = 408 * MiB
    b["gdn"] = (604 + 120) * MiB                   # weights + FP32 state r/w
    b["attn"] = (170 + ctx * 10.3 / 1024 + ctx * 1.7 / 1024) * MiB
    b["head"] = 554 * MiB
    b["ple"] = 0.0
    return b

rows = {}
for M, p in prof.items():
    stages = {k: v for k, v in p.items() if k != "uniq"}
    floor = sum(cuts[k] * CUT_US for k in stages)
    resid = sum(stages.values()) - floor
    scale = (unprof_gpu[M] - 0) / resid if resid > 0 else 1.0
    norm = {k: max(0.0, (v - cuts[k] * CUT_US)) * scale for k, v in stages.items()}
    ctx = 1000 if M != 16 else 2800
    b = bytes_gib(M, p["uniq"], ctx)
    rows[M] = {}
    for k, ms in norm.items():
        gib = b.get(k, 0.0)
        rows[M][k] = dict(ms=round(ms, 3), gib=round(gib, 4), gib_s=round(gib / (ms / 1000), 1) if ms > 0 and gib > 0 else None,
                          floor_ms=round(gib / BW * 1000, 3), pct_roof=round(100 * (gib / BW * 1000) / ms, 1) if ms > 0 and gib > 0 else None)
    tot_gib = sum(b.values())
    rows[M]["_total"] = dict(gpu_ms=unprof_gpu[M], wall_ms=wall[M], gib=round(tot_gib, 3), floor_ms=round(tot_gib / BW * 1000, 2),
                             pct_roof=round(100 * tot_gib / BW * 1000 / unprof_gpu[M], 1), uniq_experts=p["uniq"], scale=round(scale, 3))
json.dump(rows, open("roofline_baseline.json", "w"), indent=1)
for M, r in rows.items():
    print(f"== M={M}  {r['_total']}")
    for k, v in r.items():
        if k != "_total":
            print(f"  {k:11s} {v['ms']:6.2f} ms  {v['gib']:.3f} GiB  {v['gib_s'] or 0:6.1f} GiB/s  floor {v['floor_ms']:.2f}  {v['pct_roof'] or 0:5.1f}%")
