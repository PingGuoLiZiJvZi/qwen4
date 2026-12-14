"""CPU reference for a single synthetic GLM-5.3-Flash token, routed experts only."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def load(layer=3, rank=0, seed=123, magnitude=1.0, root="/model"):
    """Route a seeded normal input and read only its eight TP4 expert slices."""
    if rank not in range(4) or layer not in range(3, 45):
        raise ValueError("expected TP4 rank 0..3 and a routed backbone layer 3..44")
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}

    def get(name):
        key = f"model.language_model.layers.{layer}.mlp.{name}"
        shard = index[key]
        if shard not in files:
            files[shard] = safe_open(str(root / shard), framework="pt", device="cpu")
        return files[shard].get_tensor(key)

    rng = torch.Generator().manual_seed(seed)
    x = (torch.randn(4096, generator=rng, dtype=torch.float32) * magnitude).bfloat16()
    scores = F.linear(x.float(), get("gate.weight").float()).sigmoid()
    ids = (scores + get("gate.e_score_correction_bias")).topk(8).indices
    prob = scores[ids]
    prob = (prob / prob.sum()) * 2.5
    rows = slice(rank * 512, (rank + 1) * 512)
    blocks = slice(rank * 4, (rank + 1) * 4)
    gu, gs, down, ds = [], [], [], []
    for expert in ids.tolist():
        prefix = f"experts.{expert}."
        pair = [prefix + proj for proj in ("gate_proj", "up_proj")]
        gu.append(torch.stack([get(k + ".weight")[rows].view(torch.uint8) for k in pair]))
        gs.append(torch.stack([get(k + ".weight_scale_inv")[blocks] for k in pair]))
        down.append(get(prefix + "down_proj.weight")[:, rows].view(torch.uint8))
        ds.append(get(prefix + "down_proj.weight_scale_inv")[:, blocks])
    return dict(x=x, ids=ids.int(), prob=prob, gu=torch.stack(gu), gs=torch.stack(gs),
                down=torch.stack(down), ds=torch.stack(ds))


def _blocks(w):
    return w.reshape(*w.shape[:-2], w.size(-2)//128, 128, w.size(-1)//128, 128)


def decode(q, s):
    """Apply one FP32 multiplicative scale per 128x128 E4M3 block."""
    if (q.dtype != torch.uint8 or s.dtype != torch.float32
            or q.shape != (*s.shape[:-2], s.size(-2)*128, s.size(-1)*128)):
        raise ValueError("expected E4M3 bytes and matching FP32 block scales")
    w = q.view(torch.float8_e4m3fn).float()
    _blocks(w).mul_(s[..., :, None, :, None])
    if not torch.isfinite(w).all():
        raise ValueError("nonfinite E4M3 weight or block scale")
    return w


def reference(case, mode="fp32"):
    """Return gate/up logits, SwiGLU, down outputs and the TP-local weighted sum."""
    def weights(q, s):
        w = decode(q, s)
        if mode in ("bf16", "cube"):
            return w.bfloat16().float()
        if mode == "int8":
            tiles = _blocks(w)
            step = tiles.abs().amax(dim=(-3, -1), keepdim=True) / 127
            step.masked_fill_(step == 0, 1)
            tiles.div_(step).round_().clamp_(-127, 127).mul_(step)
        elif mode != "fp32":
            raise ValueError(f"unknown reference mode {mode}")
        return w

    gu = weights(case["gu"], case["gs"])
    logits = F.linear(case["x"].float(), gu.flatten(0, 2)).view(8, 2, 512)
    gate, up = logits.unbind(1)
    act = F.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
    if mode == "cube":
        act = act.bfloat16().float()
    dw = weights(case["down"], case["ds"])
    down = torch.stack([F.linear(a, w) for a, w in zip(act, dw)])
    combined = (down * case["prob"][:, None]).sum(0)
    return logits, act, down, combined
