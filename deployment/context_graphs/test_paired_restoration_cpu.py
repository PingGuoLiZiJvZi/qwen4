"""Exercise the actual paired-worker restoration code with CPU byte tensors.

No torch, vLLM, device, service, or HTTP import is performed. The numerical
forward itself is a fake; assertions concern the real transaction/restore code.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).with_name("paired_worker.py")


class ByteTensor:
    dtype = "uint8"
    device = "cpu"

    def __init__(self, values=(), *, storage=None, start=0, length=None):
        self.base = list(values) if storage is None else storage
        self.start = start
        self.length = len(self.base) - start if length is None else length
        self.shape = (self.length,)

    def values(self):
        return self.base[self.start:self.start + self.length]

    def numel(self):
        return self.length

    def untyped_storage(self):
        return NS(data_ptr=lambda: id(self.base), nbytes=lambda: len(self.base), base=self.base)

    def set_(self, storage, offset, shape, stride):
        self.base, self.start, self.length = storage.base, offset, shape[0]
        self.shape = shape
        return self

    def copy_(self, source, non_blocking=False):
        values = source.values()
        if len(values) != self.length:
            raise ValueError("copy length mismatch")
        self.base[self.start:self.start + self.length] = values
        return self

    def clone(self):
        return ByteTensor(self.values())

    def detach(self):
        return self

    def contiguous(self):
        return self

    def cpu(self):
        return self.clone()

    def reshape(self, *shape):
        return self

    def view(self, dtype):
        return self

    def is_floating_point(self):
        return False

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.values()[key[0]][key[1]]
        if isinstance(key, slice):
            start, stop, step = key.indices(self.length)
            if step != 1:
                raise ValueError("fake supports contiguous slices only")
            return ByteTensor(storage=self.base, start=self.start + start, length=stop - start)
        return self.values()[key]

    def __ne__(self, other):
        return ByteTensor([int(a != b) for a, b in zip(self.values(), other.values())])

    def sum(self):
        return sum(self.values())

    def nonzero(self):
        return ByteTensor([[i] for i, value in enumerate(self.values()) if value])


class PaddedOutput(ByteTensor):
    """Small token-major fake for checking logical-vs-padding comparison."""

    def __init__(self, values, rows, cols):
        super().__init__(values)
        self.shape = (rows, cols)
        self.rows, self.cols = rows, cols

    def clone(self):
        return PaddedOutput(self.values(), self.rows, self.cols)

    def cpu(self):
        return self.clone()

    def numel(self):
        return self.rows * self.cols

    def reshape(self, *shape):
        return ByteTensor(self.values())

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.rows)
            if start != 0 or step != 1:
                raise ValueError("fake supports prefix slices only")
            return ByteTensor(self.values()[: stop * self.cols])
        raise TypeError("fake supports row slices only")


def fake_modules():
    torch = ModuleType("torch")
    torch.Tensor = ByteTensor
    torch.uint8 = "uint8"
    torch.empty = lambda size, **kw: ByteTensor([0] * size)
    torch.npu = NS(synchronize=lambda *a: None, is_current_stream_capturing=lambda: False)
    torch.ops = NS(vllm=NS(qwen4_exp_prefetch_join=NS(default=object())))
    custom_ops = ModuleType("vllm_ascend.ops.register_custom_ops")
    custom_ops._prefetch_join_impl = lambda: None
    dist = ModuleType("torch.distributed")
    dist.barrier = lambda **kw: None
    def all_gather_object(destination, value, **kwargs):
        destination[:] = [value] * len(destination)
    dist.all_gather_object = all_gather_object
    torch.distributed = dist
    compilation = ModuleType("vllm.config.compilation")
    compilation.CUDAGraphMode = NS(NONE="NONE")
    forward_context = ModuleType("vllm.forward_context")

    @contextmanager
    def set_forward_context(*args, **kwargs):
        assert kwargs["skip_compiled"] is True
        yield

    forward_context.set_forward_context = set_forward_context
    forward_context.BatchDescriptor = lambda **kw: NS(**kw)
    cuda_graph = ModuleType("vllm.compilation.cuda_graph")
    cuda_graph.BatchDescriptor = lambda **kw: NS(**kw)
    offloader = ModuleType("vllm.model_executor.offloader")
    offloader.get_offloader = lambda: NS(sync_prev_onload=lambda: None)
    pending = ModuleType("vllm_ascend.distributed.device_communicators.peer_pending")
    pending._PENDING = None
    communicators = ModuleType("vllm_ascend.distributed.device_communicators")
    communicators.peer_pending = pending
    updatable = ModuleType("vllm_ascend.compilation.updatable_graph")
    updatable._ACTIVE_GRAPH = NS(get=lambda: None)
    return {"torch": torch, "torch.distributed": dist,
            "vllm_ascend.ops.register_custom_ops": custom_ops,
            "vllm.config.compilation": compilation, "vllm.forward_context": forward_context,
            "vllm.compilation.cuda_graph": cuda_graph,
            "vllm.model_executor.offloader": offloader,
            "vllm_ascend.distributed.device_communicators": communicators,
            "vllm_ascend.distributed.device_communicators.peer_pending": pending,
            "vllm_ascend.compilation.updatable_graph": updatable}, offloader


def load_source():
    namespace = {"__name__": __name__, "dataclass": dataclass, "Any": object,
                 "fields": fields, "is_dataclass": is_dataclass, "CONTROL": Path("unused"),
                 "Path": Path, "time": time, "traceback": traceback, "json": json,
                 "CHUNK_BYTES": 2, "DEFAULT_OUTPUT": Path("unused")}
    tree = ast.parse(SOURCE.read_text(), filename=str(SOURCE))
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "Snapshot":
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "PairedNPUWorker":
            nodes.extend(method for method in node.body
                         if isinstance(method, ast.FunctionDef) and method.name == "_paired_step")
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
        type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace


class PairedRestorationCPURegression(unittest.TestCase):
    def setUp(self):
        self.modules, self.offloader = fake_modules()
        self.modules[self.offloader.__name__] = self.offloader
        self.patcher = patch.dict(sys.modules, self.modules)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.ns = load_source()

    def test_b1_compressed_boundary_and_new_page(self):
        class Pages:
            def __init__(self, width):
                self.width = width

            def size(self, dim):
                assert dim == 1
                return self.width

            def __getitem__(self, address):
                row = ByteTensor(address)
                row.is_contiguous = lambda: True
                return row

        info = dict(batch=1, physical_batch=1, tokens=1, physical_tokens=1,
                    has_prefill=False, lengths=[32768])
        caches = {"q.attn": (Pages(128), Pages(128)), "q.compressed_key_cache": Pages(32)}
        md = {"q.attn": NS(slot_mapping=ByteTensor([32767])), "q.compressed_key_cache": NS(slot_mapping=ByteTensor([8191]))}
        select = self.ns["decode_row_groups"]
        groups = select(caches, md, info)
        self.assertEqual([entry["row"].values() for entry in groups], [[255, 127], [255, 127], [255, 31]])
        md["q.compressed_key_cache"].slot_mapping = ByteTensor([-1])
        with self.assertRaisesRegex(ValueError, "group boundary"):
            select(caches, md, info)
        md["q.attn"].slot_mapping = ByteTensor([32768])
        info["lengths"] = [32769]
        groups = select(caches, md, info)
        self.assertEqual([entry["row"].values() for entry in groups], [[256, 0], [256, 0]])
        with self.assertRaisesRegex(ValueError, "unpadded"):
            select(caches, md, dict(info, physical_tokens=2))

    def test_storage_aliases_and_offset_views_restore_whole_backing(self):
        backing = ByteTensor([1, 2, 3, 4])
        groups = self.ns["storage_groups"]([("left", backing[:2]), ("right", backing[2:])])
        self.assertEqual(len(groups), 1)
        snapshots = self.ns["snapshot_storages"](groups)
        backing.copy_(ByteTensor([7, 8, 9, 0]))
        self.ns["restore_storages"](snapshots)
        self.assertEqual(backing.values(), [1, 2, 3, 4])
        self.assertEqual(snapshots[0].names, ["left", "right"])

    def run_pair(self, *, mismatch=False, eager_error=False, compare_error=False):
        cache, inputs, output = ByteTensor([1, 2, 3, 4]), ByteTensor([5, 6]), ByteTensor([7, 8])
        @dataclass
        class Metadata:
            lengths: ByteTensor
        metadata = Metadata(ByteTensor([9, 10]))
        metadata.runtime_attached = ByteTensor([21, 22])
        # Separate views reproduce the aliasing of graph-managed output buffers.
        graph_output = [output[:1], output[1:]]
        eager_observed = []

        def full(desc):
            cache.copy_(ByteTensor([11, 12, 13, 14]))
            inputs.copy_(ByteTensor([15, 16]))
            output.copy_(ByteTensor([17, 18]))
            metadata.lengths.copy_(ByteTensor([19, 20]))
            metadata.runtime_attached.copy_(ByteTensor([23, 24]))
            return graph_output

        ops = self.modules["torch"].ops.vllm
        original_join = ops.qwen4_exp_prefetch_join

        def eager(**model_inputs):
            self.assertIs(ops.qwen4_exp_prefetch_join.default, original_join.default)
            ops.qwen4_exp_prefetch_join()
            eager_observed.append((cache.values(), inputs.values(), metadata.lengths.values(),
                                   metadata.runtime_attached.values()))
            cache.copy_(ByteTensor([11, 12, 13, 14 if not mismatch else 99]))
            inputs.copy_(ByteTensor([41, 42]))
            output.copy_(ByteTensor([17 if not mismatch else 98, 18]))
            metadata.lengths.copy_(ByteTensor([45, 46]))
            metadata.runtime_attached.copy_(ByteTensor([47, 48]))
            if eager_error:
                raise RuntimeError("injected eager failure")
            return [output[:1], output[1:]]

        parallel = NS(pipeline_parallel_size=1, data_parallel_size=1)
        runner = NS(vllm_config=NS(speculative_config=None, parallel_config=parallel,
                                   kv_transfer_config=None), kv_caches=[cache],
                    kv_caches_by_layer={"same_storage": cache[:2]}, model=eager)
        local = {"model_inputs": {"input_ids": inputs}, "attn_metadata": {"attention": metadata},
                 "input_batch": NS(num_tokens_after_padding=2, is_padding=None),
                 "slot_mappings_by_layer": {}, "skip_compiled": False}
        if compare_error:
            self.ns["compare_caches"] = lambda *a: (_ for _ in ()).throw(RuntimeError("injected comparison failure"))
        with tempfile.TemporaryDirectory() as directory:
            control = {"output_dir": directory, "id": "restore-test"}
            call = lambda: self.ns["_paired_step"](None, runner, full,
                NS(num_active_loras=0), local, control, {"batch": 2}, NS(rank_in_group=0, world_size=2, cpu_group=None))
            if eager_error or compare_error:
                if eager_error:
                    with self.assertRaises(RuntimeError):
                        call()
                else:
                    call()
            else:
                returned = call()
                self.assertIs(returned, graph_output)
            report = json.loads((Path(directory) / "restore-test-rank0.json").read_text())
        self.assertIs(ops.qwen4_exp_prefetch_join, original_join)
        self.assertEqual(eager_observed, [([1, 2, 3, 4], [5, 6], [9, 10], [21, 22])])
        self.assertEqual(cache.values(), [11, 12, 13, 14])
        self.assertEqual(inputs.values(), [15, 16])
        self.assertEqual(output.values(), [17, 18])
        self.assertEqual(metadata.lengths.values(), [19, 20])
        self.assertEqual(metadata.runtime_attached.values(), [23, 24])
        self.assertTrue(report["restored"])
        return report

    def test_equal_pair_preserves_original_full_result(self):
        self.assertEqual(self.run_pair()["status"], "equal")

    def test_padding_only_output_difference_is_ignored(self):
        reference = PaddedOutput([1, 2, 3, 4], 2, 2)
        candidate = PaddedOutput([1, 2, 9, 9], 2, 2)
        report = self.ns["compare_output"](reference, candidate, logical_tokens=1)[0]
        self.assertTrue(report["equal"])
        self.assertFalse(report["full_equal"])
        self.assertEqual(report["ignored_padding_elements"], 2)

    def test_mismatch_does_not_leak_eager_state_or_output_alias(self):
        self.assertEqual(self.run_pair(mismatch=True)["status"], "different")

    def test_eager_exception_restores_original_full_result(self):
        self.assertEqual(self.run_pair(eager_error=True)["status"], "error")

    def test_comparison_exception_restores_original_full_result(self):
        self.assertEqual(self.run_pair(compare_error=True)["status"], "error")


if __name__ == "__main__":
    unittest.main(verbosity=2)
