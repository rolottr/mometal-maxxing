# Qwen4-35B-A3B MTP head, step 2 of 2 (step 1: scripts/qwen4_mtp_fetch.py). Quantizes the BF16 mtp.* tensors of
# Qwen/Qwen4-35B-A3B the way mlx-lm's convert treats the main model
# (mlx_lm/models/qwen4_exp/checkpoint.py sanitize, then nn.quantize with the model's quant_predicate):
#   - experts: gate_up_proj [E, 2I, D] split into switch_mlp.gate_proj (first I rows) and switch_mlp.up_proj,
#     down_proj -> switch_mlp.down_proj
#   - norms stored as w for a (1 + w) scale get 1 + w (q_norm, k_norm, hc_norm, the indexer q/k_layernorm, and the two
#     GemmaRMSNorm pre-fusion norms pre_fc_norm_embedding / pre_fc_norm_hidden), computed in BF16 as sanitize does
#   - block_inject_weight rows appended to input_mix_weight_down (before quantization, as sanitize does)
#   - every linear weight quantized with mx.quantize(group_size=64, bits=4) (affine), scales and biases BF16;
#     the MoE router (mlp.gate.weight) stays BF16
# Writes OUT_DIR/model-mtp.safetensors and OUT_DIR/manifest.json; `mometal ... --mtp OUT_DIR` loads it. With OUT_DIR =
# ~/.cache/mometal/mtp/<name> (<name>: the Hugging Face repo name of the 4-bit model, e.g. Qwen4-35B-A3B-4bit for
# mlx-community/Qwen4-35B-A3B-4bit) the default `--mtp auto` finds it (Qwen4Model::find_mtp). Needs mlx.
#   python3 -I scripts/qwen4_mtp_quantize.py WORK_DIR/mtp_bf16.safetensors ~/.cache/mometal/mtp/Qwen4-35B-A3B-4bit
import json
import os
import sys

import mlx.core as mx

REPO = "Qwen/Qwen4-35B-A3B"
REV = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"

FOLD = (
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "q_layernorm.weight",
    "k_layernorm.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)


def main():
    src, out_dir = sys.argv[1], sys.argv[2]
    w = mx.load(src)
    out = {}
    notes = {}
    for k, v in w.items():
        assert k.startswith("mtp."), k
        if k.endswith("mlp.experts.gate_up_proj"):
            base = k[: -len("experts.gate_up_proj")]
            mid = v.shape[-2] // 2
            out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if k.endswith("mlp.experts.down_proj"):
            out[k[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"] = v
            continue
        if k.endswith(FOLD):
            v = 1.0 + v
            notes[k] = "bf16, stored as 1 + w"
        out[k] = v
    for k in [k for k in out if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        down = p + "input_mix_weight_down.weight"
        out[down] = mx.concatenate([out[down], out.pop(k)], axis=-2)
        notes[down] = "block_inject_weight rows appended, then 4-bit"
    final = {}
    for k, v in out.items():
        is_linear = k.endswith(".weight") and v.ndim >= 2 and not k.endswith("mlp.gate.weight")
        if is_linear:
            assert v.dtype == mx.bfloat16 and v.shape[-1] % 64 == 0, (k, v.dtype, v.shape)
            q, s, b = mx.quantize(v, group_size=64, bits=4)
            base = k[: -len(".weight")]
            final[base + ".weight"] = q
            final[base + ".scales"] = s
            final[base + ".biases"] = b
            notes.setdefault(k, "4-bit affine g64")
        else:
            assert v.dtype == mx.bfloat16, (k, v.dtype)
            final[k] = v
            notes.setdefault(k, "bf16 as stored")
    mx.eval(final)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "model-mtp.safetensors")
    mx.save_safetensors(path, final, metadata={"format": "mlx", "source": f"{REPO}@{REV}"})
    manifest = {
        "source": {"repo": REPO, "revision": REV, "tensors": "mtp.* (31 tensors, BF16), fetched with HTTP range requests"},
        "format": "mlx affine 4-bit, group 64 (mx.quantize), scales and biases bfloat16",
        "mlx_version": mx.__version__,
        "conversion": [
            "mlp.experts.gate_up_proj [E, 2I, D] split into switch_mlp.gate_proj (rows 0..I-1) and switch_mlp.up_proj",
            "mlp.experts.down_proj -> switch_mlp.down_proj",
            "norms holding w for a (1 + w) scale stored as 1 + w (bf16): " + ", ".join(FOLD),
            "attn/mlp_hyper_connection.block_inject_weight rows appended to input_mix_weight_down before quantization",
            "every linear weight quantized; mlp.gate.weight (router) and all norms kept bf16",
        ],
        "tensors": {k: notes.get(k + ".weight", notes.get(k, "")) for k in sorted(out)},
        "shapes": {k: list(v.shape) for k, v in sorted(final.items())},
        "dtypes": {k: str(v.dtype) for k, v in sorted(final.items())},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("wrote", path, os.path.getsize(path), "bytes,", len(final), "tensors")


if __name__ == "__main__":
    main()
