"""Fixed B2 Qwen4 K=3 decode. Each launch submits one mixed C/V kernel."""
import torch

from ..api import Round, allocate_round
from .program import BF, I32, Program

MAX_LEN = 1 << 20


class State:
    """QSA histories are append-only. Rings retain old data during verification."""
    def __init__(self, lengths, capacity):
        self.lengths = lengths
        self.device = lengths.device
        if lengths.shape != (2,) or lengths.dtype != I32 or not 8 <= capacity <= MAX_LEN:
            raise ValueError("expected B2 int32 lengths and room for two rounds")
        self.capacity = capacity
        self.groups = (capacity + 16383) // 16384 * 4096

        def alloc(*shape, dtype=BF):
            return torch.zeros(shape, device=self.device, dtype=dtype)

        self.kv = alloc(10, 2, 4, 2, 256)
        self.qsa = alloc(10, 2, self.groups, 128)
        self.raw = alloc(10, 2, 8, 128)
        self.slots = alloc(2, dtype=I32)
        self.gdn = alloc(30, 2, 4, 16, 128, 128)
        self.conv = alloc(30, 2, 7, 4096)
        self.ple = alloc(2, 13, 8192)
        self.ngram = alloc(2, 2, dtype=I32)
        self.draft = alloc(5, 2, 2048, 2, 128)

def make_step(rank, ids, lengths, capacity):
    device = torch.device("npu", rank)
    ids = torch.as_tensor(ids, dtype=I32)
    lengths = torch.as_tensor(lengths, dtype=I32)
    if (ids.shape != (2, 4) or lengths.shape != (2,) or
            not 0 <= min(lengths.tolist()) <= max(lengths.tolist()) <= capacity - 8):
        raise ValueError("invalid initial B2 inputs")
    x = allocate_round(2, device, None)
    x.ids.copy_(ids)
    x.lengths.copy_(lengths)
    return Round(x.ids, x.lengths, x.winners, x.emitted, x.accepted, State(x.lengths, capacity))


def fuse_hc(ops, stage):
    """Fuse only adjacent, identical residual rows. Never cross PLE."""
    positions = {}
    merged = []
    for i, op in enumerate(ops):
        positions[i] = len(merged)
        if (op[0] == 2 and op[4:8] == [32, 2048, 4, 1] and merged
                and merged[-1][0] == 5 and merged[-1][1] == op[1]):
            merged[-1][4:6] = op[2:4]
            positions[i] -= 1
        else:
            merged.append(op.copy())
    return merged, [(positions[i], name) for i, name in stage]


class B2(Program):
    batch = 2

    def bind(self, step, w, pointers):
        s = step.state
        self.bound = step
        self.stage = []
        self.usage = []
        self.selection = []

        def mark(name):
            self.stage.append((len(self.ops), name))

        def rms(x, weight, block=None):
            y = self.new(8, 2048)
            if block is None:
                self.add(2, x, weight, y, 8, 2048, 1, 0)
            else:
                self.add(39, x, block, x, weight, y)
            return y

        def attention(q, cache, lengths, draft=False):
            d = 128 if draft else 256
            logits = self.new(8, 8, 2112, dtype=torch.float32)
            prob = self.new(8, 8, 2112)
            y = self.new(8, 8*d)
            self.add(24, q, cache, logits, 8, 2112, d)
            self.add(32, lengths, logits, prob, draft)
            self.add(25, prob, cache, y, d)
            return y

        def project_reduce(x, weight):
            self.linear(x, weight, self.buffers()[self.rank])
            return self.reduce()

        rope = self.rope[256]
        draft_rope = self.rope[128]
        indices = torch.arange(s.groups, dtype=I32).to(self.device)
        features = []
        scores = self.new(8, 4, s.groups, dtype=torch.float32)
        parts = self.new(8, s.groups // 4096, 1024, dtype=torch.float32)
        main_cache = self.new(8, 2112, 2, 256)
        lengths = step.lengths
        mark("T0")
        self.add(42, lengths, s.capacity, self.links.pages[self.rank], step.ids)
        x = self.embedding(step.ids, w["embed"])
        hidden = self.new(8, 8192)
        self.add(13, x, hidden)
        for layer in range(40):
            if layer == 1:
                mark("T1")
                sizes, offsets, mult, proj, query, key, norm, conv = w["ple"]
                self.add(21, step.ids, s.ngram, sizes, offsets, mult, *pointers, self.buffers()[self.rank])
                table = self.reduce()
                gated = self.new(8, 8192)
                self.add(22, hidden, self.linear(table, proj), query, key, norm, gated, s.ple, lengths)
                self.add(23, lengths, s.ple, conv, gated, hidden)
            mark("T2")
            x, mix = self.hc(hidden, w[f"attn_hc{layer}"])
            if layer in (20, 24, 28, 32, 36):
                features.append(x)
            if layer % 4 != 3:
                g = layer - layer // 4
                proj, conv, params, norm, o = w[f"attn{layer}"]
                mark("T3")
                inp = self.linear(x, proj)
                mark("T4")
                qkv, y = self.new(8, 4096), self.new(8, 2048)
                prepared = self.new(8 * (2048 + 32), dtype=torch.float32)
                self.add(19, lengths, s.conv[g], inp, conv, qkv, params, prepared)
                self.add(20, s.slots, s.gdn[g], qkv, inp, prepared, norm, y)
                mark("T5")
                out = project_reduce(y, o)
            else:
                j = layer // 4
                index, qn, kn, qkv, q_norm, k_norm, o = w[f"attn{layer}"]
                mark("T6")
                raw = self.linear(x, index)
                queries = self.new(8, 4, 128)
                self.add(26, lengths, raw, qn, rope, queries, s.raw[j])
                self.add(27, lengths, s.raw[j], kn, rope, s.qsa[j], s.groups)
                self.add(24, queries, s.qsa[j], scores, 2, s.groups, 128, lengths)
                picked = self.new(8, 512, dtype=I32)
                self.add(28, lengths, scores, indices, parts, s.groups)
                self.add(29, parts, picked, s.groups // 4096, lengths)
                self.selection.append(picked)
                mark("T7")
                proj = self.linear(x, qkv)
                q = self.new(8, 2048)
                self.add(30, lengths, proj, q_norm, k_norm, rope, q, s.kv[j], s.capacity)
                mark("T8")
                self.add(31, lengths, s.kv[j], s.capacity, picked, main_cache)
                result = attention(q, main_cache, lengths)
                mark("T7")
                y = self.new(8, 2048)
                self.add(33, result, proj, y)
                out = project_reduce(y, o)
            mark("T2")
            self.add(5, hidden, out, mix)
            x, mix = self.hc(hidden, w[f"mlp_hc{layer}"])
            mark("T9")
            out, aux = self.moe(x, w[f"moe{layer}"])
            self.usage.append(aux[2])
            self.stage.append((len(self.ops) - 6, "T10"))
            mark("T2")
            self.add(5, hidden, out, mix)

        x, _ = self.hc(hidden, w["final"])
        mark("T11")
        winners = self.top(self.linear(x, w["lm"]))
        anchors = self.new(2, 4, dtype=I32)
        end = self.new(2, dtype=I32)
        mark("V")
        self.add(16, *winners, step.ids, lengths, step.winners, step.emitted, anchors, step.accepted, end, 1)
        mark("D0")
        x = self.embedding(anchors, w["embed"], True)
        mark("D1")
        concat = self.new(8, 10240)
        self.add(34, *features, concat)
        context = rms(self.linear(concat, w["context"][0]), w["context"][1])

        def convolve(x, spec, delta=None):
            side = int(delta is not None)
            if not side:
                delta = self.linear(x, spec[0])
            y = self.new(8, 2048)
            self.add(38, x, delta, spec[1], y, side)
            return y, delta

        block = None
        for i in range(5):
            norm, ac, kv, qkv, qn, kn, o, post, mc, up, down = w[f"draft{i}"]
            mark("D1")
            self.add(35, lengths, step.accepted, self.linear(context, kv), kn, draft_rope, s.draft[i])
            mark("D2")
            a, delta = convolve(rms(x, norm, block), ac)
            mark("D3")
            q, new = self.new(8, 1024), self.new(8, 256)
            self.add(36, end, self.linear(a, qkv), qn, kn, draft_rope, q, new)
            mark("D4")
            cache = self.new(8, 2112, 2, 128)
            self.add(37, end, s.draft[i], new, cache)
            result = attention(q, cache, end, True)
            mark("D3")
            out = project_reduce(result, o)
            mark("D2")
            y, delta = convolve(rms(x, post, convolve(out, ac, delta)[0]), mc)
            mark("D5")
            mid = self.new(8, 3072)
            self.add(8, self.linear(y, up), mid, 3072, 0)
            out = project_reduce(mid, down)
            mark("D2")
            block = convolve(out, mc, delta)[0]

        final = rms(x, w["draft_norm"], block)
        proposals = self.new(6, 2048)
        self.add(40, final, proposals)
        mark("D6")
        top = self.top(self.linear(proposals, w["lm"], rows=6), True)
        self.candidates = self.new(6, 32, dtype=torch.float32)
        self.add(17, *top, self.candidates)
        mark("D7")
        projection, prev, nxt = w["selector"]
        selector = self.linear(proposals, projection, rows=6)
        self.add(41, step.ids, s.ngram, step.accepted, end, s.slots, lengths)
        self.add(18, anchors, self.candidates, selector, prev, nxt, step.ids, self.links.pages[self.rank])
        if self.exchanges != 95:
            raise RuntimeError(f"unexpected exchange count {self.exchanges}")
        self.freeze()

    def freeze(self):
        self.ops, self.stage = fuse_hc(self.ops, self.stage)
        super().freeze()

    def launch(self, step):
        if step is not self.bound or torch.npu.current_stream(self.device).npu_stream != self.stream:
            raise ValueError("use the Round and current stream bound at prepare time")
        self.run(step.trace)
