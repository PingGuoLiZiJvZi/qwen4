"""Shared B1/B2 matrices and references to vLLM's per-rank NZ experts."""
import json
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open

from .program import BF, pack


class Checkpoint:
    def __init__(self, root="/model", draft="/dflash2"):
        self.root = Path(root)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.draft = safe_open(str(Path(draft) / "model.safetensors"), framework="pt")
        self.files = {}

    def __call__(self, key):
        if key.startswith("draft."):
            return self.draft.get_tensor(key[6:])
        if key != "lm_head.weight":
            key = "model.language_model." + key
        file = self.index[key]
        if file not in self.files:
            self.files[file] = safe_open(str(self.root / file), framework="pt")
        return self.files[file].get_tensor(key)


class MoEWeights(NamedTuple):
    router: torch.Tensor
    router_b1: torch.Tensor
    shared_up: torch.Tensor
    shared_down: torch.Tensor
    gate_nz: torch.Tensor
    down_nz: torch.Tensor


def weights(ckpt, rank, device, owners):
    """Yield one packed dictionary per worker, shared by both batch sizes.

    The model loader already owns each layer's 256 routed experts in format 29.
    Keep their physical [E,N,K] tensors alive and pack just the shared expert.
    """
    device = torch.device(device)
    if rank not in (0, 1) or len(owners) != 40:
        raise ValueError("expected TP2 rank and 40 ordered BF16 NZ expert owners")
    for i, owner in enumerate(owners):
        for tensor, shape in ((owner.gate_physical, (256, 512, 2048)),
                              (owner.down_physical, (256, 2048, 256))):
            if (tensor.shape != shape or tensor.device != device or tensor.dtype != BF
                    or not tensor.is_contiguous() or tensor.storage_offset() != 0):
                raise ValueError(f"layer {i}: invalid physical expert weights for {device}")

    def to(x):
        return x.contiguous().to(device)

    def tp(x, dim=0):
        return x.chunk(2, dim=dim)[rank]

    def packed(x):
        return to(pack(x))

    def join(*slices):
        return packed(torch.cat(slices))

    def pad(w):
        return torch.nn.functional.pad(w, (0, 0, 0, -w.size(0) % 64))

    def hc(name, final=False):
        down = ckpt(name + ".input_mix_weight_down.weight")
        if final:
            down = torch.nn.functional.pad(down, (0, 0, 0, 64))
        else:
            down = torch.cat([down, ckpt(name + ".block_inject_weight.weight")])
        return (to(ckpt(name + ".hc_norm.weight")), to(pack(pad(down), tile=16)),
                packed(ckpt(name + ".input_mix_weight_up.weight")))

    yield "embed", to(tp(ckpt("embed_tokens.weight")))
    yield "lm", packed(tp(ckpt("lm_head.weight")))
    yield "final", hc("hyper_connection_mixer", True)
    prefix = "layers.1.ple."
    yield "ple", (
        *(to(ckpt(prefix + "ple_embedding." + k)) for k in
          ("ngram_heads_vocab_sizes", "ngram_heads_offsets", "layer_multipliers")),
        join(ckpt(prefix + "key_proj.weight"), ckpt(prefix + "value_proj.weight")),
        *(to(ckpt(prefix + name + ".weight")) for name in ("norm_query", "norm_key", "norm_conv")),
        to(ckpt(prefix + "conv1d.weight").reshape(8192, 4).T))
    for i in range(40):
        prefix = f"layers.{i}."
        yield f"attn_hc{i}", hc(prefix + "attn_hyper_connection")
        yield f"mlp_hc{i}", hc(prefix + "mlp_hyper_connection")

        def w(name):
            return ckpt(prefix + name + ".weight")

        if i % 4 != 3:
            prefix += "linear_attn."

            def qkv(t):
                return [tp(x) for x in t.split((2048, 2048, 4096))]

            proj = torch.cat([*qkv(w("in_proj_qkv")), tp(w("in_proj_z")),
                              tp(w("in_proj_b")), tp(w("in_proj_a"))])
            conv = torch.cat(qkv(w("conv1d").reshape(8192, 4))).T
            yield f"attn{i}", (
                packed(pad(proj)), to(conv),
                to(torch.cat([tp(ckpt(prefix + "A_log")), tp(ckpt(prefix + "dt_bias"))])),
                to(w("norm")), packed(tp(w("out_proj"), 1)))
        else:
            prefix += "self_attn."
            yield f"attn{i}", (
                packed(w("indexer.index_qk_proj")), to(w("indexer.q_layernorm")),
                to(w("indexer.k_layernorm")), join(tp(w("q_proj")), tp(w("k_proj")), tp(w("v_proj"))),
                to(w("q_norm")), to(w("k_norm")), packed(tp(w("o_proj"), 1)))
        prefix = f"layers.{i}.mlp."
        router = pad(torch.cat([w("gate"), w("shared_expert_gate")]))
        yield f"moe{i}", MoEWeights(
            packed(router), to(pack(router, tile=16)),
            join(tp(w("shared_expert.gate_proj")), tp(w("shared_expert.up_proj"))),
            packed(tp(w("shared_expert.down_proj"), 1)),
            owners[i].gate_physical, owners[i].down_physical)

    yield "context", (packed(ckpt("draft.fc.weight")), to(ckpt("draft.hidden_norm.weight")))
    for i in range(5):
        prefix = f"draft.layers.{i}."

        def conv(name):
            return packed(w(name + ".kernel_projection")), to(ckpt(prefix + name + ".base_kernel"))

        k, v = tp(w("self_attn.k_proj")), tp(w("self_attn.v_proj"))
        yield f"draft{i}", (
            to(w("input_layernorm")), conv("attention_conv"), join(k, v),
            join(tp(w("self_attn.q_proj")), k, v),
            to(w("self_attn.q_norm")), to(w("self_attn.k_norm")), packed(tp(w("self_attn.o_proj"), 1)),
            to(w("post_attention_layernorm")), conv("mlp_conv"),
            join(tp(w("mlp.gate_proj")), tp(w("mlp.up_proj"))), packed(tp(w("mlp.down_proj"), 1)))
    yield "draft_norm", to(ckpt("draft.norm.weight"))
    prefix = "draft.candidate_selector."
    yield "selector", (packed(w("hidden_projection")), to(ckpt(prefix + "predecessor_codebook")),
                       to(ckpt(prefix + "successor_codebook")))
