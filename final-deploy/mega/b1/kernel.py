"""B1 device program and its single mixed AIC/AIV launch."""
import ctypes
from pathlib import Path

import torch
import torch_npu

from ..api import Round
from .weights import rope


class Program:
    def __init__(self, rank, library="/out/build/libmega_b1.so"):
        self.rank = rank
        self.device = torch.device(f"npu:{rank}")
        self.library = Path(library).resolve(strict=True)
        self._launch = ctypes.CDLL(str(self.library)).launch
        self._launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        self.ops = []
        self.tensors = []

    def add(self, opcode, *args):
        assert len(args) < 16
        self.tensors.extend(t for t in args if isinstance(t, torch.Tensor))
        self.ops.append([opcode] + [t.data_ptr() if isinstance(t, torch.Tensor) else t for t in args]
                        + [0] * (15 - len(args)))

    def linear(self, x, w, y, expert=0, *, routed_nz=0):
        n, k = w.size(-4) * 64, w.size(-3) * 16
        assert x.shape[-1] == k and (isinstance(y, int) or y.shape[-1] == n) and x.size(-2) in (3, 4)
        self.add(1, x, w, y, x.size(-2), k, n, expert, 0, 0, routed_nz)

    def freeze(self):
        self.commands = torch.tensor(self.ops, dtype=torch.int64, device=self.device)
        self.stream = torch.npu.current_stream(self.device).npu_stream
        self.address = self.commands.data_ptr()
        self.size = len(self.ops)

    def run(self, trace=None):
        if trace is not None and (trace.dtype != torch.int64 or trace.device != self.device
                                  or not trace.is_contiguous() or trace.numel() < self.size + 1):
            raise ValueError("expected contiguous device int64 trace with one initial timestamp")
        status = self._launch(self.stream, self.address, self.size, trace.data_ptr() if trace is not None else None)
        if status:
            raise RuntimeError(f"qwen4_mega_b1 launch failed ({status})")


class B1(Program):
    """Compile the fixed dataflow into a read-only device descriptor array."""

    batch = 1

    def __init__(self, rank, state, peer, **kwargs):
        super().__init__(rank, **kwargs)
        self.state, self.peer = state, peer
        self.step = state.step
        if self.device != self.step.ids.device or rank != peer.rank:
            raise ValueError("cross-rank object")
        self.calls = 0
        self.ranges = []
        self.scratch = {}
        self.routes = []
        self.selections = []

    def tmp(self, name, *shape, dtype=torch.bfloat16):
        if name not in self.scratch:
            self.scratch[name] = torch.empty(shape, dtype=dtype, device=self.device)
        t = self.scratch[name]
        assert tuple(t.shape) == shape and t.dtype == dtype
        return t

    def mark(self, stage):
        self.ranges.append((stage, len(self.ops)))

    def embedding(self, draft):
        self.mark("D0" if draft else "T0")
        p = self.peer
        bounds = () if draft else (self.step.lengths, self.state.capacity, self.step.accepted, p.ptr)
        self.add(11, self.step.ids, self.emb, p.slots()[0], self.rank, int(draft), *bounds)
        y = self.tmp("emb", 4, 2048)
        p.reduce(self, y)
        if not draft:
            self.add(20, y, self.hidden)
        return y

    def ple(self, weights, pointers):
        self.mark("T1")
        p = self.peer
        sizes, offsets, mult, projection, query, key, norm, conv = weights
        table = self.tmp("table", 4, 2048)
        self.add(21, self.step.ids, self.state.ngram, sizes, offsets, mult, *pointers, p.slots()[0])
        p.reduce(self, table)
        proj = self.tmp("ple_proj", 4, 10240)
        self.linear(table, projection, proj)
        gated = self.tmp("gated", 4, 8192)
        self.add(22, proj, self.hidden, key, query, norm, gated, self.state.ple, self.step.lengths)
        self.add(23, self.step.lengths, self.state.ple, conv, gated, self.hidden)

    def hc(self, weights, pending, final=False, capture=0):
        self.mark("T2")
        weight, down, up = weights
        norm = self.tmp("hc_norm", 4, 8192)
        self.add(2, self.hidden, weight, norm, 4, *pending)
        # B2 pads to 320 rows. B1 consumes a prefix of the same tile-16 panels.
        width = 256 if final else 272
        injection = 0 if final else self.tmp("injection", 4, 16)
        projected = self.tmp("hc_final" if final else "hc_down", 4, width)
        self.add(34, norm, down[:width // 16], projected, 4, 8192, width)
        low = self.tmp("low_rank", 4, 256)
        self.add(3, projected, low, injection, width)
        gates = self.tmp("hc_gates", 4, 8192)
        self.linear(low, up, gates)
        self.add(4, norm, gates, self.x, capture)
        return injection

    def gdn(self, i, weights):
        self.mark("T3")
        j = i - i//4
        weight, conv, ab, norm, output = weights
        projected = self.tmp("gdn_proj", 4, 6208)
        self.linear(self.x, weight, projected)
        self.mark("T4")
        v = self.tmp("gdn_v", 16, 4, 128)
        prepared = self.tmp("gdn_inputs", 8192+128, dtype=torch.float32)
        o = self.tmp("gdn_out", 4, 2048)
        y = self.tmp("gdn_y", 4, 2048)
        self.add(17, self.step.lengths, self.state.conv[j], projected, conv, v, ab, prepared)
        self.add(18, self.step.accepted, self.state.checkpoints[j], v, prepared, o)
        self.add(19, o, projected, norm, y)
        self.mark("T5")
        self.linear(y, output, self.peer.slots()[0])

    def attention(self, projection, qnorm, knorm, j, selected=None, context=None):
        draft = selected is None
        d = 128 if draft else 256
        q = self.tmp(f"q{d}", 4, 8, d)
        kv = self.tmp("query_kv", 4, 2, d) if draft else self.state.kv[j]
        args = (self.step.accepted, context, self.state.draft[j]) if draft else ()
        self.add(27, self.step.lengths, projection, q, kv, qnorm, knorm,
                 self.rope[d], d, *args)
        self.mark("D4" if draft else "T8")
        gathered = self.tmp(f"gather{d}", 4, 2176, 2, d)
        self.add(28, self.step.lengths, self.state.draft[j] if draft else kv,
                 kv if draft else selected, gathered, d)
        logits = self.tmp("qk", 4, 8, 2176, dtype=torch.float32)
        probs = self.tmp("prob", 4, 8, 2176)
        out = self.tmp(f"attn{d}", 4, d * 8)
        self.add(29, q, gathered, logits, d)
        self.add(30, self.step.lengths, logits, probs, d)
        self.add(31, probs, gathered, out, d)
        if not draft:
            self.add(32, out, projection)
        return out

    def qsa(self, i, weights):
        self.mark("T6")
        j = i//4
        index, qn, kn, qkv, q_norm, k_norm, output = weights
        idx = self.tmp("index_proj", 4, 640)
        self.linear(self.x, index, idx)
        iq = self.tmp("index_q", 16, 128)
        self.add(24, self.step.lengths, idx, self.state.raw[j], self.state.index[j], iq,
                 qn, kn, self.rope[256])
        scores = self.tmp("scores", 2048, 16, 128, dtype=torch.float32)
        self.add(25, self.step.lengths, iq, self.state.index[j], scores)
        banks = [self.tmp(name, 4, 64, 1024, dtype=torch.float32) for name in ("top_a", "top_b")]
        sel = self.tmp(f"selected{j}", 4, 512, dtype=torch.int32)
        self.selections.append(sel)
        self.add(26, self.step.lengths, scores, self.ramp, *banks, sel)
        self.mark("T7")
        proj = self.tmp("qsa_proj", 4, 4608)
        self.linear(self.x, qkv, proj)
        out = self.attention(proj, q_norm, k_norm, j, selected=sel)
        self.mark("T7")
        self.linear(out, output, self.peer.slots()[0])

    def moe(self, i, weights):
        self.mark("T9")
        raw = self.tmp("router", 4, 320, dtype=torch.float32)
        self.add(35, self.x, weights.router_b1, raw, 4, 2048, 320)
        slots, ids = (self.tmp(name, 4, 8, dtype=torch.int32) for name in ("slots", "top8"))
        expert = self.tmp(f"union{i}", 40, dtype=torch.int32)
        self.routes.append(expert)
        prob = self.tmp("route_prob", 4, 16)
        self.add(5, raw, prob, ids)
        self.add(6, ids, expert, slots)
        self.mark("T10")
        gate = self.tmp("moe_gate", 33, 4, 512)
        act = self.tmp("moe_act", 33, 4, 256)
        y = self.tmp("moe_out", 33, 4, 2048)
        self.linear(self.x, weights.shared_up, gate, expert, routed_nz=weights.gate_nz)
        self.add(7, gate, act, expert)
        self.linear(act, weights.shared_down, y, expert, routed_nz=weights.down_nz)
        self.add(8, y, prob, slots, self.peer.slots()[0])

    def vocabulary(self, x, draft):
        self.mark("D6" if draft else "T11")
        k = 16 if draft else 1
        logits = self.tmp("vocab", 4, 124160)
        self.linear(x, self.lm_head, logits)
        tmp = self.tmp("candidate", 4, 1280, dtype=torch.float32)
        self.add(12, logits, tmp, self.rank, k)
        slots = self.peer.slots()
        self.add(13, tmp, slots[0], k)
        self.peer.publish(self)
        first, second = slots[::-1] if self.rank else slots
        if draft:
            pairs = self.tmp("pairs", 3, 32, dtype=torch.float32)
            self.add(15, first, second, pairs)
            return pairs
        self.mark("V")
        step = self.step
        self.add(14, first, second, step.ids, step.winners, step.emitted,
                 step.accepted, step.lengths, self.state.ngram)

    def draft(self, w):
        hidden = self.embedding(True)
        self.mark("D1")
        ctx = self.tmp("features", 4, 2048)
        fc, hidden_norm = w["context"]
        self.linear(self.aux, fc, ctx)
        self.add(2, ctx, hidden_norm, ctx, 1)
        mixed = self.tmp("mixed", 4, 2048)
        coeff = self.tmp("coeff", 4, 512)
        residual = self.tmp("residual", 4, 2048)
        attn = self.tmp("d_attn", 4, 1280)
        keyval = self.tmp("ctx_kv", 4, 256)
        up = self.tmp("d_up", 4, 6144)
        act = self.tmp("d_act", 4, 3072)
        for i in range(5):
            norm, ac, kv, qkv, qn, kn, output, post, mc, gate_up, down = w[f"draft{i}"]
            self.mark("D1")
            self.linear(ctx, kv, keyval)
            for mlp in (False, True):
                self.mark("D2")
                self.add(2, hidden, post if mlp else norm, self.x, 1, residual if mlp or i else 0)
                projection, base = mc if mlp else ac
                self.linear(self.x, projection, coeff)
                self.add(33, self.x, base, coeff, mixed, 0)
                if mlp:
                    self.mark("D5")
                    self.linear(mixed, gate_up, up)
                    self.add(7, up, act)
                    self.linear(act, down, self.peer.slots()[0])
                else:
                    self.mark("D3")
                    self.linear(mixed, qkv, attn)
                    out = self.attention(attn, qn, kn, i, context=keyval)
                    self.mark("D3")
                    self.linear(out, output, self.peer.slots()[0])
                self.peer.reduce(self, self.block)
                self.mark("D2")
                self.add(33, self.block, base, coeff, residual, 1)
        self.add(2, hidden, w["draft_norm"], self.x, 1, residual)
        pairs = self.vocabulary(self.x[1:], True)
        self.mark("D7")
        selector, prev, nxt = w["selector"]
        projection = self.tmp("selector", 3, 256)
        self.linear(self.x[1:], selector, projection)
        edges = self.tmp("edges", 16, 8, dtype=torch.float32)
        for row in range(3):
            self.add(16, self.step.ids, pairs, prev, projection, nxt, row, edges)
        self.peer.publish(self)

    def build(self, w, pointers):
        if w["embed"].device != self.device or pointers.ptrs.device != self.device:
            raise ValueError("weights and host table must belong to the current rank")
        self.hidden = self.tmp("hidden", 4, 8192)
        self.aux = self.tmp("aux", 4, 10240)
        self.block = self.tmp("block", 4, 2048)
        self.x = self.tmp("x", 4, 2048)
        self.ramp = torch.arange(262144, dtype=torch.int32).to(self.device)
        self.rope = {256: rope(64, self.state.capacity, self.device),
                     128: rope(128, self.state.capacity, self.device)}
        self.emb = w["embed"]
        self.lm_head = w["lm"]
        self.embedding(False)
        pending = ()
        for i in range(40):
            if i == 1:
                self.mark("T2")
                self.add(2, self.hidden, 0, 0, 4, *pending)
                self.ple(w["ple"], pointers)
                pending = ()
            capture = self.aux[:, (i-20)//4*2048:] if i in (20,24,28,32,36) else 0
            inject = self.hc(w[f"attn_hc{i}"], pending, capture=capture)
            if i%4 == 3:
                self.qsa(i, w[f"attn{i}"])
            else:
                self.gdn(i, w[f"attn{i}"])
            self.peer.reduce(self, self.block)
            inject = self.hc(w[f"mlp_hc{i}"], (self.block, inject))
            self.moe(i, w[f"moe{i}"])
            self.peer.reduce(self, self.block)
            pending = self.block, inject
        self.hc(w["final"], pending, final=True)
        self.vocabulary(self.x, False)
        self.draft(w)
        if self.peer.index != 96:
            raise RuntimeError(f"expected 96 ordered exchanges, got {self.peer.index}")
        self.freeze()
        return self

    def launch(self, step: Round):
        if step is not self.step or torch.npu.current_device() != self.rank:
            raise ValueError("step or rank differs from bound descriptors")
        if self.stream != torch.npu.current_stream().npu_stream:
            raise ValueError("step must run on its preparation stream")
        self.run(step.trace)
        self.calls += 1
