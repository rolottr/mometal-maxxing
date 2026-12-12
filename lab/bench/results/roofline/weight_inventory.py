#!/usr/bin/env python3
"""Per-subsystem weight byte inventory of an MLX safetensors checkpoint (reads headers only)."""
import json, struct, sys, os, re, collections

d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
files = sorted(set(idx["weight_map"].values()))
cat = collections.defaultdict(int)
cnt = collections.defaultdict(int)
examples = {}
DT = {"F32": 4, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "U8": 1, "I8": 1, "I64": 8, "U16": 2}

def classify(n):
    if "vision" in n or "visual" in n:
        return "vision"
    if "mtp" in n:
        return "mtp"
    if "embed_tokens" in n and "ple" not in n:
        return "embed"
    if "lm_head" in n:
        return "lm_head"
    if ".ple." in n or "ple_" in n:
        return "ple"
    if "switch_mlp" in n:
        return "moe_routed_" + ("down" if "down_proj" in n else "gateup")
    if "shared_expert_gate" in n:
        return "moe_shared_gate"
    if "shared_expert" in n:
        return "moe_shared_" + ("down" if "down_proj" in n else "gateup")
    if re.search(r"mlp\.gate\.", n):
        return "moe_router"
    if "linear_attn" in n:
        return "gdn"
    if "self_attn" in n or "indexer" in n:
        return "qsa"
    if "hc" in n or "hyper" in n:
        return "hc"
    if "norm" in n:
        return "norm"
    return "other"

for f in files:
    with open(os.path.join(d, f), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        s0, s1 = meta["data_offsets"]
        c = classify(name)
        cat[c] += s1 - s0
        cnt[c] += 1
        examples.setdefault(c, []).append(name) if len(examples.get(c, [])) < 4 else None

tot = 0
for c in sorted(cat, key=lambda k: -cat[k]):
    tot += cat[c]
    print(f"{c:22s} {cat[c]/2**30:8.4f} GiB  ({cat[c]/2**20:10.1f} MiB)  n={cnt[c]:5d}  e.g. {examples[c][:2]}")
print(f"{'TOTAL':22s} {tot/2**30:8.4f} GiB")
