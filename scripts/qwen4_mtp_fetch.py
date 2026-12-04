# Qwen4-35B-A3B MTP head, step 1 of 2: fetches the mtp.* tensors of Qwen/Qwen4-35B-A3B at a pinned revision with HTTP
# range requests (only the shards' headers and those tensors, about 1.7 GB) and writes them, unchanged (BF16), into
# OUT_DIR/mtp_bf16.safetensors. Step 2: scripts/qwen4_mtp_quantize.py. OUT_DIR is a work directory (it can be deleted
# after step 2).
#   python3 -I scripts/qwen4_mtp_fetch.py OUT_DIR
import json
import os
import struct
import subprocess
import sys

REPO = "Qwen/Qwen4-35B-A3B"
REV = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"


def curl_range(url, a, b, out):
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-r", f"{a}-{b}", "-o", out, url], check=True)


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(out_dir, "index.json")
    if not os.path.exists(idx_path):
        subprocess.run(["curl", "-sSfL", "-o", idx_path, BASE + "model.safetensors.index.json"], check=True)
    wm = json.load(open(idx_path))["weight_map"]
    shards = sorted({f for k, f in wm.items() if k.startswith("mtp.")})
    tensors = {}
    for f in shards:
        lenp = os.path.join(out_dir, f + ".len")
        curl_range(BASE + f, 0, 7, lenp)
        n = struct.unpack("<Q", open(lenp, "rb").read())[0]
        hdrp = os.path.join(out_dir, f + ".hdr")
        curl_range(BASE + f, 8, 8 + n - 1, hdrp)
        hdr = json.load(open(hdrp))
        for k, v in hdr.items():
            if not k.startswith("mtp."):
                continue
            a, b = v["data_offsets"]
            part = os.path.join(out_dir, "part_" + k)
            if not (os.path.exists(part) and os.path.getsize(part) == b - a):
                print("fetch", k, v["dtype"], v["shape"], b - a, flush=True)
                curl_range(BASE + f, 8 + n + a, 8 + n + b - 1, part)
            if os.path.getsize(part) != b - a:
                raise RuntimeError(f"{k}: got {os.path.getsize(part)} bytes, expected {b - a}")
            tensors[k] = (v["dtype"], v["shape"], part, f)
    missing = [k for k in wm if k.startswith("mtp.") and k not in tensors]
    if missing:
        raise RuntimeError(f"missing {missing}")
    # One safetensors file with all mtp.* tensors, in name order.
    names = sorted(tensors)
    header, off = {}, 0
    for k in names:
        dt, sh, part, _ = tensors[k]
        sz = os.path.getsize(part)
        header[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + sz]}
        off += sz
    header["__metadata__"] = {"format": "pt", "source": f"{REPO}@{REV}"}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    dst = os.path.join(out_dir, "mtp_bf16.safetensors")
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(hb)))
        o.write(hb)
        for k in names:
            with open(tensors[k][2], "rb") as p:
                while True:
                    buf = p.read(1 << 24)
                    if not buf:
                        break
                    o.write(buf)
    for k in names:
        os.remove(tensors[k][2])
    print("wrote", dst, os.path.getsize(dst), "bytes,", len(names), "tensors")


if __name__ == "__main__":
    main()
