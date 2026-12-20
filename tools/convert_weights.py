#!/usr/bin/env python
"""Convert StyleTTS2 PyTorch checkpoints (.pth / .t7) to a flat safetensors file.

- Keeps only inference modules (drops ASR aligner, JDC pitch extractor,
  discriminators, optimizers, ...).
- Strips the `module.` DataParallel prefix.
- Folds `weight_norm` (weight_g/weight_v) and `spectral_norm`
  (weight_orig/weight_u/weight_v) into plain `weight` tensors.
- Renames PL-BERT (`bert` module) weights under `bert.*`.

Usage:
    python tools/convert_weights.py \
        --ckpt  <epochs_2nd_00020.pth> \
        --out   models/styletts2-libritts/model.safetensors \
        [--plbert <step_1000000.t7>]   # optional; falls back to ckpt['net']['bert']
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

KEEP_MODULES = [
    "text_encoder",
    "bert_encoder",
    "predictor",
    "decoder",
    "style_encoder",
    "predictor_encoder",
    "diffusion",
]


def strip_module(name: str) -> str:
    while name.startswith("module."):
        name = name[len("module."):]
    return name


def fold_state_dict(prefix: str, sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a flat dict `prefix.key -> tensor` with norms folded."""
    out: dict[str, torch.Tensor] = {}
    keys = {strip_module(k): v for k, v in sd.items()}
    handled: set[str] = set()

    for name, tensor in keys.items():
        if name.endswith(".weight_g"):
            base = name[: -len(".weight_g")]
            v = keys[base + ".weight_v"]
            g = tensor
            # weight_norm: w = g * v / ||v|| per output channel (dim 0)
            v_flat = v.reshape(v.shape[0], -1)
            norm = v_flat.norm(p=2, dim=1).reshape([-1] + [1] * (v.dim() - 1))
            out[f"{prefix}{base}.weight"] = (g * v / norm).contiguous()
            handled.add(base + ".weight_g")
            handled.add(base + ".weight_v")
        elif name.endswith(".weight_orig"):
            base = name[: -len(".weight_orig")]
            w = tensor
            u = keys[base + ".weight_u"]
            v = keys[base + ".weight_v"]
            w_mat = w.reshape(w.shape[0], -1)
            sigma = torch.dot(u, torch.mv(w_mat, v))
            out[f"{prefix}{base}.weight"] = (w / sigma).contiguous()
            handled.add(base + ".weight_orig")
            handled.add(base + ".weight_u")
            handled.add(base + ".weight_v")
    for name, tensor in keys.items():
        if name in handled:
            continue
        if name.endswith((".weight_g", ".weight_v", ".weight_orig", ".weight_u")):
            continue
        out[f"{prefix}{name}"] = tensor.contiguous()
    return out


def convert(ckpt_path: Path, plbert_path: Path | None) -> dict[str, torch.Tensor]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    net = ckpt["net"] if "net" in ckpt else ckpt
    out: dict[str, torch.Tensor] = {}

    for mod in KEEP_MODULES:
        if mod not in net:
            raise SystemExit(f"checkpoint has no module '{mod}' (found: {list(net.keys())})")
        sd = net[mod]
        if mod == "diffusion":
            # AudioDiffusionConditional keeps two references to the same
            # transformer (`diffusion.net` and `unet`), so the state dict has
            # duplicated tensors. Keep only the `diffusion.net.*` alias.
            cleaned = {}
            for k, v in sd.items():
                k = strip_module(k)
                if k.startswith("diffusion."):
                    k = k[len("diffusion."):]
                if k.startswith("net."):
                    cleaned[k] = v
            sd = cleaned
        out.update(fold_state_dict(f"{mod}.", sd))

    # PL-BERT (ALBERT). Prefer the dedicated .t7 checkpoint when given because it
    # is the exact file StyleTTS2's loader uses; otherwise use net['bert'].
    if plbert_path is not None:
        bert_ckpt = torch.load(str(plbert_path), map_location="cpu", weights_only=False)
        bert_sd = bert_ckpt["net"] if "net" in bert_ckpt else bert_ckpt
        cleaned = {}
        for k, v in bert_sd.items():
            k = strip_module(k)
            if k.startswith("encoder."):
                k = k[len("encoder."):]  # Utils/PLBERT/util.py strips this prefix
            cleaned[k] = v
        bert_sd = cleaned
    else:
        bert_sd = {strip_module(k): v for k, v in net["bert"].items()}
    for drop in ("embeddings.position_ids", "pooler.weight", "pooler.bias"):
        bert_sd.pop(drop, None)
    for k, v in bert_sd.items():
        out[f"bert.{k}"] = v.contiguous()

    return {k: v.to(torch.float32).contiguous() for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--plbert", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    tensors = convert(args.ckpt, args.plbert)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out))
    total = sum(t.numel() for t in tensors.values())
    manifest = {
        "source_ckpt": args.ckpt.name,
        "dtype": "float32",
        "num_tensors": len(tensors),
        "num_params": total,
        "modules": sorted({k.split(".")[0] for k in tensors}),
        "tensors": {k: list(v.shape) for k, v in sorted(tensors.items())},
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {args.out} ({len(tensors)} tensors, {total/1e6:.1f}M params)")
    for mod in manifest["modules"]:
        n = sum(1 for k in tensors if k.startswith(mod + "."))
        p = sum(tensors[k].numel() for k in tensors if k.startswith(mod + "."))
        print(f"  {mod}: {n} tensors, {p/1e6:.2f}M params")


if __name__ == "__main__":
    main()
