"""||theta_ckpt - theta_0||_2 for every checkpoint-* of each unlearning run, theta_0 = the LLaDA-8B retain100 SFT model.
Streams safetensors tensor by tensor on CPU (float32 accumulation).
usage: python scripts/dlm/weight_l2.py <run dir> [<run dir> ...] [--base <model dir>]
"""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

args = sys.argv[1:]
base = Path("saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")
if "--base" in args:
    i = args.index("--base")
    base = Path(args[i + 1])
    del args[i:i + 2]


def tensors(d):
    """name -> file for a sharded or single-file safetensors model."""
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return {k: d / f for k, f in json.load(open(idx))["weight_map"].items()}
    return {k: d / "model.safetensors" for k in safe_open(d / "model.safetensors", "pt").keys()}


def l2(ckpt):
    a, b = tensors(base), tensors(ckpt)
    assert a.keys() == b.keys(), f"{ckpt}: parameter names differ from the base model"
    files = {}
    def get(f, k):
        if f not in files:
            files[f] = safe_open(f, "pt")
        return files[f].get_tensor(k).float()
    diff = norm0 = 0.0
    for k in a:
        t0 = get(a[k], k)
        diff += (get(b[k], k) - t0).pow(2).sum().item()
        norm0 += t0.pow(2).sum().item()
    return diff ** .5, (diff / norm0) ** .5


print(f"{'run':<60s} {'ckpt':>16s} {'epoch':>5s} {'||d||_2':>10s} {'||d||/||theta0||':>17s}")
for run in map(Path, args):
    ckpts = sorted(run.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    for c in ckpts or [run]:  # no checkpoints saved -> the final model only
        if not list(c.glob("*.safetensors")):
            continue
        ep = json.load(open(c / "trainer_state.json"))["epoch"]
        d, r = l2(c)
        print(f"{run.name:<60s} {c.name if ckpts else 'final':>16s} {ep:5.1f} {d:10.4f} {r:17.3e}", flush=True)
