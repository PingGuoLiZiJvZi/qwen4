"""B2 fixed-shape command buffers and persistent TP2 exchange pages."""
import ctypes as c
from pathlib import Path

import torch

from ..ipc import Links

BF = torch.bfloat16
I32 = torch.int32


def pack(w, tile=64):
    *prefix, n, k = w.shape
    if tile not in (16, 64) or w.dtype != BF or n % tile or k % 256 or k > 10240:
        raise ValueError((w.dtype, w.shape))
    return w.reshape(*prefix, n // tile, tile, k // 16, 16).transpose(-3, -2).contiguous()


def check(status):
    if status:
        raise RuntimeError(f"Ascend runtime returned {status}")


class Program:
    def __init__(self, rank, links, library="/out/build/libmega_b2.so"):
        self.rank, self.links = rank, links
        self.epoch = self.exchanges = 0
        self.ops, self.refs = [], []
        self.device = torch.device("npu", rank)
        torch.npu.set_device(rank)
        self.library = Path(library).resolve(strict=True)
        self.fn = c.CDLL(str(self.library)).launch
        self.fn.argtypes = (c.c_void_p, c.c_void_p, c.c_uint32, c.c_void_p, c.c_uint32)

    def new(self, *shape, dtype=BF):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def add(self, code, *args):
        if len(args) > 15:
            raise ValueError("command overflow")
        words = [code]
        for arg in args:
            if isinstance(arg, torch.Tensor):
                if not arg.is_contiguous() or arg.device != self.device:
                    raise ValueError((arg.shape, arg.stride(), arg.device, self.device))
                self.refs.append(arg)
                arg = arg.data_ptr()
            words.append(int(arg))
        self.ops.append(words + [0] * (16 - len(words)))

    def linear(self, x, w, y=None, experts=0, rows=8, *, routed_nz=0):
        tile = w.shape[-2]
        n, k = w.shape[-4] * tile, w.shape[-3] * 16
        if tile != 64 and (tile, n, k, rows) != (16, 320, 8192, 8):
            raise ValueError("unsupported B2 panel geometry")
        if rows not in (6, 8) or w.dtype != BF:
            raise ValueError((rows, w.shape))
        if y is None:
            y = self.new(rows, n)
        fp32 = isinstance(y, torch.Tensor) and y.dtype == torch.float32
        if fp32 and (rows, k, n) != (8, 2048, 320):
            raise ValueError("only GateLinear produces FP32 projection outputs")
        self.add(1, x, w, y, rows, k, n, experts, tile == 16, fp32, routed_nz)
        return y

    def buffers(self):
        if self.exchanges >= Links.COUNT:
            raise ValueError("too many exchanges")
        return tuple(page + 128 + self.exchanges * Links.STRIDE for page in self.links.pages)

    def exchange(self):
        left, right = slots = self.buffers()
        self.add(10, slots[self.rank] - 64, slots[1 - self.rank] - 64,
                 self.links.pages[self.rank], self.exchanges + 1)
        self.exchanges += 1
        return left, right

    def reduce(self):
        y = self.new(8, 2048)
        self.add(11, *self.exchange(), y)
        return y

    def embedding(self, ids, table, draft=False):
        self.add(12, ids, table, self.buffers()[self.rank], self.rank, draft)
        return self.reduce()

    def hc(self, x, weights):
        normalized = self.new(8, 8192)
        self.add(2, x, weights[0], normalized, 32, 2048, 4, 1)
        gate = self.linear(normalized, weights[1])
        low, inject = self.new(8, 256), self.new(8, 16)
        if gate.shape != (8, 320):
            raise ValueError("HC down projection requires padded [8, 320]")
        self.add(3, gate, low, inject)
        high = self.linear(low, weights[2])
        y = self.new(8, 2048)
        self.add(4, normalized, high, y)
        return y, inject

    def moe(self, x, weights):
        logits = self.linear(x, weights.router, self.new(8, 320, dtype=torch.float32))
        ids, prob = self.new(8, 8, dtype=I32), self.new(8, 16, dtype=torch.float32)
        self.add(6, logits, ids, prob)
        experts, slots = self.new(72, dtype=I32), self.new(8, 8, dtype=I32)
        self.add(7, ids, experts, slots)
        gate, mid, partial = [self.new(65, 8, n) for n in (512, 256, 2048)]
        self.linear(x, weights.shared_up, gate, experts, routed_nz=weights.gate_nz)
        self.add(8, gate, mid, 256, experts)
        self.linear(mid, weights.shared_down, partial, experts, routed_nz=weights.down_nz)
        self.add(9, partial, slots, prob, self.buffers()[self.rank])
        return self.reduce(), (ids, prob, experts, slots, gate, mid, partial)

    def top(self, logits, draft=False):
        rows, k = (6, 16) if draft else (8, 1)
        partial = self.new(rows, 8, 32, dtype=torch.float32)
        self.add(14, logits, partial, rows, k, self.rank)
        self.add(15, partial, self.buffers()[self.rank], rows, k)
        return self.exchange()

    def freeze(self):
        self.waits = self.new(self.exchanges, dtype=torch.int64)
        if self.exchanges:
            for command in self.ops:
                if command[0] == 10:
                    command[5] = self.waits.data_ptr() + 8 * (command[4] - 1)
        self.cmd = torch.tensor(self.ops, dtype=torch.int64, device=self.device)
        self.stream = torch.npu.current_stream(self.device).npu_stream
        self.ptr = self.cmd.data_ptr()

    def run(self, trace=None):
        if trace is not None and (trace.dtype != torch.int64 or trace.device != self.device
                                  or trace.numel() <= len(self.ops) or not trace.is_contiguous()):
            raise ValueError("invalid B2 cycle trace")
        self.epoch += 1
        tag = self.epoch
        if self.links is not None:
            tag = self.links.epochs[self.rank] + 1
            if tag > 0xffffffff:
                raise OverflowError("B2 peer epoch exhausted")
            self.links.epochs[self.rank] = tag
        check(self.fn(self.stream, self.ptr, len(self.ops), trace.data_ptr() if trace is not None else 0,
                      tag))
