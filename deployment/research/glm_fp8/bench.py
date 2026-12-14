"""B1 TP4-local GLM-5.3-Flash routed experts. Run via ./run.sh test."""
import argparse
import ctypes as c
import json
import math
import statistics
import struct
import time
from pathlib import Path

import torch

from reference import decode, load, reference

LOOKUP, BITS, CUBE, EXPAND, EXPAND_BITS = range(5)
NAMES = ["fp8_lut", "fp8_bits", "bf16_cube", "lut_gm_cube", "bits_gm_cube"]
DEV = "npu:0"
BF = torch.bfloat16
FP = torch.float32


def codebook():
    # Numeric definition independent of the torch float8 decoder.
    table = []
    for i in range(256):
        e, m = divmod(i & 127, 8)
        v = m * 2**-9 if e == 0 else (8+m) * 2.0**(e-10)
        if i & 127 == 127:
            v = math.nan
        table.append(-v if i & 128 else v)
    return torch.tensor(table, dtype=FP)


def scale_values():
    scales = set()
    blocks = 0
    for file in Path("/model").glob("model-*.safetensors"):
        with file.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
            for name, spec in header.items():
                if (".mlp.experts." not in name or not name.endswith("_scale_inv")
                        or not name.startswith("model.language_model.layers.")
                        or int(name.split(".")[3]) >= 45):
                    continue
                start, end = spec["data_offsets"]
                assert spec["dtype"] == "F32" and end-start == 2048
                f.seek(size + 8 + start)
                scales.update(struct.unpack("<512f", f.read(2048)))
                blocks += 512
    if blocks != 42*288*3*512 or len(scales) != 52:
        raise ValueError((blocks, len(scales)))
    return torch.tensor(sorted(scales))


def initialize():
    import torch_npu  # noqa: F401
    acl = c.CDLL("libascendcl.so")
    if torch.npu.device_count() != 1:
        raise RuntimeError("need one visible NPU")
    device = c.c_int()
    if acl.aclrtGetPhyDevIdByUserDevId(0, c.byref(device)) or device.value != 10:
        raise RuntimeError(f"unexpected physical device {device.value}")
    torch.npu.set_device(0)
    if torch.tensor([1.0], dtype=BF, device=DEV).cpu().item() != 1.0:
        raise RuntimeError("preflight failed")
    if acl.aclrtSetOpExecuteTimeOut(3):
        raise RuntimeError("could not set execution timeout")
    print("physical NPU", device.value, torch.npu.get_device_name(0))
    fn = c.CDLL("/out/build/libglm_fp8.so").launch
    fn.argtypes = (c.c_void_p, c.c_void_p, c.c_uint32)
    stream = torch.npu.current_stream().npu_stream

    def run(cmd, mode):
        rc = fn(stream, cmd.data_ptr(), mode)
        if rc:
            raise RuntimeError(f"launch returned {rc}")
    return run


def command(*args):
    data = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if not arg.is_contiguous() or arg.device != torch.device(DEV):
                raise ValueError((arg.shape, arg.stride(), arg.device))
            arg = arg.data_ptr()
        data.append(arg)
    return torch.tensor(data, dtype=torch.int64, device=DEV)


def check_decode(run, scales):
    # 254 finite codes, both zero signs and all subnormals, repeated over all lanes.
    q = torch.arange(256, dtype=torch.uint8)
    q[[127, 255]] = 0
    s = torch.cat([scales, scales[:(-len(scales)) % 8]])
    q = q.repeat(len(s), 32)
    ref = q.view(torch.float8_e4m3fn).float() * s[:, None]
    scale, table = s.to(DEV), codebook().to(DEV)
    for mode in (LOOKUP, BITS):
        out = torch.full_like(ref, math.nan, device=DEV)
        raw = (pair(q) if mode == BITS else q).to(DEV)
        cmd = command(0, 0, raw, scale, 0, len(s), table, 0, 0, 0, out)
        run(cmd, len(NAMES) + mode)
        torch.npu.synchronize()
        actual = out.cpu()
        different = (actual.view(torch.int32) != ref.view(torch.int32))
        print(NAMES[mode], "scales", len(scales), "finite codes", 254,
              "FP32 bit mismatches", different.sum().item(), "/", actual.numel())
        if different.any():
            i, j = different.nonzero()[0].tolist()
            raise AssertionError((i, j, q[i, j].item(), s[i].item(), ref[i, j].item(), actual[i, j].item()))


def pair(q):
    # Adjacent bytes are taken from the first and second half of each tile.
    return q.view(-1, 2, 4096).transpose(1, 2).contiguous()


def pack(w, nz):
    # Raw FP8 tiles are row major. Cube weights use the same panel order in NZ.
    k = w.size(-1)
    return w.view(-1, 64, k//(16 if nz else 128), 16 if nz else 128).transpose(1, 2).contiguous()


class Routed:
    """FP8 resident expert slots, independent of the order of future routes."""

    def __init__(self, ids, gu, gs, down, ds):
        n = len(ids)
        if not (8 <= n <= 288 and ids.unique().numel() == n and ids.min() >= 0 and ids.max() < 288):
            raise ValueError("expected unique, valid resident expert IDs")
        slots = torch.full((288,), -1, dtype=torch.int32)
        order = ids.argsort()
        slots[ids[order].long()] = torch.arange(n, dtype=torch.int32)
        self.loaded = slots
        self.slots = slots.to(DEV)
        self.weights = []
        for w, s, shape in ((gu, gs, (n, 2, 512, 4096)), (down, ds, (n, 4096, 512))):
            if (w.shape != shape or w.dtype != torch.uint8 or s.dtype != FP
                    or s.shape != (*shape[:-2], shape[-2]//128, shape[-1]//128)):
                raise ValueError("invalid TP4 expert tensor")
            if ((w & 127) == 127).any() or not (torch.isfinite(s) & (s > 0)).all():
                raise ValueError("invalid FP8 codes or block scales")
            q = pack(w.index_select(0, order), False)
            planar = q.view(-1, 64, 2, 64).transpose(1, 2).contiguous()
            self.weights.extend((pair(planar).to(DEV), s.index_select(0, order).to(DEV)))

    def bind(self, x, prob, ids, splits, act, partial, out):
        # IDs are trusted router outputs. For a sparse fixture the caller verifies
        # residency before launch. A full layer has all 288 experts.
        expected = [((4096,), BF), ((8,), FP), ((8,), torch.int32), ((4, 8, 2, 512), FP),
                    ((8, 512), FP), ((8, 4096), FP), ((4096,), FP)]
        for arg, (shape, dtype) in zip((x, prob, ids, splits, act, partial, out), expected):
            if arg.shape != shape or arg.dtype != dtype:
                raise ValueError((arg.shape, arg.dtype))
        return command(x, prob, *self.weights, 0, splits, act, partial, out, 0, 0, ids, self.slots)


class Layer:
    def __init__(self, case):
        self.x, self.prob, self.table = (v.to(DEV) for v in (case["x"], case["prob"], codebook()))
        self.raw, self.nz, self.bf16, self.workspace, self.scale = [], [], [], [], []
        self.routed = Routed(case["ids"], case["gu"], case["gs"], case["down"], case["ds"])
        if (self.routed.loaded[case["ids"].long()] < 0).any():
            raise ValueError("route references a missing expert")
        self.ids = case["ids"].to(DEV)
        self.paired_nz = []
        for w, s in ((case["gu"], case["gs"]), (case["down"], case["ds"])):
            fp = decode(w, s)  # also rejects both nonfinite codes
            q, nz = pack(w, False), pack(w, True)
            self.raw.append(q.to(DEV))
            self.nz.append(nz.to(DEV))
            self.paired_nz.append(pair(nz).to(DEV))
            self.bf16.append(pack(fp.bfloat16(), True).to(DEV))
            self.workspace.append(torch.empty_like(self.bf16[-1]))
            self.scale.append(s.repeat_interleave(2, dim=-2).to(DEV))
        self.splits = torch.empty(4, 8, 2, 512, device=DEV)
        self.act = [torch.empty(8, 512, dtype=dt, device=DEV) for dt in (FP, BF)]
        self.partial = torch.empty(8, 4096, device=DEV)
        self.out = torch.empty(4096, device=DEV)
        self.cmds = [self.build(mode) for mode in range(len(NAMES))]

    def build(self, mode):
        if mode == BITS:
            return self.routed.bind(self.x, self.prob, self.ids, self.splits,
                                    self.act[0], self.partial, self.out)
        packed = self.nz if mode == EXPAND else self.paired_nz if mode == EXPAND_BITS else self.raw
        cube_w = self.workspace if mode >= EXPAND else self.bf16
        return command(self.x, self.prob, packed[0], self.scale[0], packed[1], self.scale[1],
                       self.table, self.splits, self.act[int(mode >= CUBE)], self.partial,
                       self.out, *cube_w)

    def forward(self, run, mode):
        act = self.act[int(mode >= CUBE)]
        if mode >= EXPAND:
            for buf in self.workspace:
                buf.fill_(math.nan)
        for buf in (act, self.splits, self.partial, self.out):
            buf.fill_(math.nan)
        run(self.cmds[mode], mode)
        torch.npu.synchronize()
        g = self.splits.cpu()
        logits = g[0] if mode >= CUBE else g[0] + g[1] + g[2] + g[3]
        return logits, act.cpu().float(), self.partial.cpu(), self.out.cpu()


def diff(x, y):
    delta = x.double() - y.double()
    return dict(rel_l2=(delta.norm() / y.double().norm()).item(),
                max_abs=delta.abs().max().item(), different=(x != y).sum().item())


def control(case, y, splits):
    # Reproduce the observed 64-lane non-fused product/add and adjacent
    # binary reduction on CPU. All operands here are the unpacked checkpoint.
    def projection(w, x):
        w = w.unflatten(-1, (-1, 64))
        x = x.unflatten(-1, (-1, 64))
        acc = torch.zeros_like(w[..., 0, :])
        for i in range(w.size(-2)):
            acc += w[..., i, :] * x[..., i, :]
        while acc.size(-1) > 1:
            acc = acc[..., ::2] + acc[..., 1::2]
        return acc.squeeze(-1)

    gu = decode(case["gu"], case["gs"]).unflatten(-1, (4, 1024))
    tmp = projection(gu, case["x"].float().view(4, 1024)).movedim(-1, 0)
    assert torch.equal(tmp, splits), diff(tmp, splits)
    logits = tmp[0] + tmp[1] + tmp[2] + tmp[3]
    assert torch.equal(logits, y[0])
    down = projection(decode(case["down"], case["ds"]), y[1][:, None])
    assert torch.equal(down, y[2]), diff(down, y[2])
    combined = sum(down * case["prob"][:, None])
    assert torch.equal(combined, y[3])
    gate, up = y[0].unbind(1)
    act = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
    print("CPU same-order projections and combine exact, SiLU error", diff(y[1], act))
    assert diff(y[1], act)["rel_l2"] < 1.e-6


def compare(run, case, layer, details=True):
    ref = reference(case)
    outputs = {}
    for mode in range(len(NAMES)):
        y = layer.forward(run, mode)
        target = ref if mode < CUBE else reference(case, "cube") if mode == CUBE else outputs[CUBE]
        errors = [diff(a, b) for a, b in zip(y, target)]
        if details:
            print(NAMES[mode], "stages", errors)
            if mode == LOOKUP:
                control(case, y, layer.splits.cpu())
        if mode == CUBE:
            gate, up = y[0].unbind(1)
            ctrl = (torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)).bfloat16().float()
            if details or not torch.equal(ctrl, y[1]):
                print("cube activation vs CPU with same gate/up", diff(y[1], ctrl))
            assert torch.equal(ctrl, y[1])
            # Reuse device activations to isolate Cube reduction and combine.
            dw = decode(case["down"], case["ds"]).bfloat16().float()
            down = torch.stack([torch.mv(w, a) for a, w in zip(y[1], dw)])
            assert diff(y[2], down)["rel_l2"] < 1.e-5
            assert diff(y[3], (y[2]*case["prob"][:, None]).sum(0))["rel_l2"] < 1.e-6
        for i, (actual, truth) in enumerate(zip(y, target)):
            if not torch.isfinite(actual).all():
                raise AssertionError((NAMES[mode], i, "nonfinite"))
            if mode < CUBE and errors[i]["rel_l2"] > 1.e-5:
                raise AssertionError((NAMES[mode], i, actual.flatten()[:8], truth.flatten()[:8]))
            if mode == CUBE and i == 0 and errors[i]["rel_l2"] > 1.e-5:
                raise AssertionError((NAMES[mode], i, actual.flatten()[:8], truth.flatten()[:8]))
            if mode >= EXPAND:
                assert torch.equal(actual, truth), errors[i]
            if mode == BITS:
                assert torch.equal(actual, outputs[LOOKUP][i]), "decoders differ"
        outputs[mode] = y
        if mode >= EXPAND:
            for a, b in zip(layer.bf16, layer.workspace):
                assert torch.equal(a.cpu(), b.cpu()), "BF16 expansion mismatch"
    if details:
        # Change the router tensors in place, retaining every weight address
        # and the command buffer. Check the changed accumulation order too.
        ids, prob = case["ids"], case["prob"]
        layer.ids.copy_(ids.roll(3))
        layer.prob.copy_(prob.roll(3))
        shifted = layer.forward(run, BITS)
        for got, expected in zip(shifted[:3], outputs[BITS][:3]):
            assert torch.equal(got, expected.roll(3, 0))
        assert torch.equal(shifted[3], sum(shifted[2] * prob.roll(3)[:, None]))
        layer.ids.copy_(ids)
        layer.prob.copy_(prob)
        print("in-place top8 permutation exact")
    return dict(fp32=ref[-1], fused=outputs[BITS][-1], cube=outputs[CUBE][-1],
                bf16=reference(case, "bf16")[-1], int8=reference(case, "int8")[-1])


def measure(run, layers, samples=20):
    assert len(layers) >= 4
    us, wall = ([[] for _ in NAMES] for j in range(2))
    batches = [[(layer.cmds[m], m) for layer in layers] for m in range(len(NAMES))]
    for i in range(-2, samples):
        for idx in range(len(NAMES)):
            mode = (idx + i) % len(NAMES)
            a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start = time.perf_counter_ns()
            a.record()
            for cmd, m in batches[mode]:
                run(cmd, m)
            b.record()
            torch.npu.synchronize()
            if i >= 0:
                wall[mode].append((time.perf_counter_ns()-start)/1000/len(layers))
                us[mode].append(a.elapsed_time(b)*1000/len(layers))
    results = {}
    for mode, times in enumerate(us):
        mid = statistics.median(times)
        results[NAMES[mode]] = dict(median_us=mid, wall_us=statistics.median(wall[mode]), mean_us=statistics.mean(times),
                                   min_us=min(times), max_us=max(times),
                                   logical_fp8_GBs=48*2**20/(mid*1000))
    print("event time", samples, "groups of", len(layers), results)
    return dict(summary=results, samples_us=us, wall_us=wall, group=len(layers))


def errors(y):
    return {k: diff(v, y["fp32"]) for k, v in y.items() if k != "fp32"}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["codes", "smoke", "full"])
    args = parser.parse_args()
    scales = scale_values() if args.action in ("codes", "full") else None
    run = initialize()
    if scales is not None:
        check_decode(run, scales)
    if args.action == "codes":
        return
    layers, results, rank_outputs = [], [], {}
    cases = [(3, i, 123, 1.) for i in range(4)] + [(23, 2, 777, 1.), (44, 3, 973, 1.), (3, 0, 123, 8.)]
    for i, params in enumerate(cases):
        case = load(*params)
        print("case", params, case["ids"].tolist())
        layer = Layer(case)
        y = compare(run, case, layer, i == 0)
        metrics = errors(y)
        results.append(dict(input=params, ids=case["ids"].tolist(), error=metrics))
        print("local", metrics)
        if args.action == "smoke":
            break
        if i < 4:
            for key, value in y.items():
                rank_outputs.setdefault(key, []).append(value)
        if params[-1] == 1.:
            layers.append(layer)
    if args.action == "full":
        tp = errors({k: sum(v) for k, v in rank_outputs.items()})
        print("serial TP4 sum", tp)
        timing = measure(run, layers)
        Path("/out/results.json").write_text(json.dumps(
            dict(cases=results, tp_sum=tp, timing=timing), indent=2) + "\n")


if __name__ == "__main__":
    main()
