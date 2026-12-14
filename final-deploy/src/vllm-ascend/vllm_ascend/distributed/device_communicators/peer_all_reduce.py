# SPDX-License-Identifier: Apache-2.0
"""Opt-in small BF16 SUM for two local NPU ranks using CANN IPC Notify.

Captured graphs use a two-slot ring. Each captured graph starts by draining the
peer's outstanding reads, then alternates slots. Inside a graph the peer's
arrival notification for round k-1 is recorded after its read of round k-2, so
our wait on it proves the alternate slot is free; the explicit read-complete
handshake is unnecessary. Eager calls (prefill, warmup, uncaptured graphs) use
a third slot and keep the original arrival plus read-complete handshake.

IPC handles and storage live for the worker context lifetime, including all
captured graphs; process teardown releases them. Do not free them when merely
destroying a Python graph or a process-group wrapper.
"""

import ctypes
import socket
import threading

import torch
import torch.distributed as dist

from vllm_ascend.distributed.device_communicators import peer_pending
from vllm_ascend.ops.triton.peer_all_reduce import publish_peer_input, sum_peer_inputs

_KEY_BYTES = 65
_ALLOCATION_BYTES = 2 * 1024 * 1024
_MAX_ELEMENTS = 64 * 2048
_NOTIFY_DISABLE_PID_VALIDATION = 0x02
_NOTIFY_ENABLE_PEER_ACCESS = 0x02
_MEM_DISABLE_PID_VALIDATION = 0x01
_MEM_ENABLE_PEER_ACCESS = 0x01
_WAIT_TIMEOUT_MS = 30_000

# Graph protocol: slots 0 and 1 alternate inside every captured graph. Eager
# calls own slot 2 and never share a buffer with a captured graph, so a graph
# boundary can only reuse a slot that the peer last touched inside a graph,
# which the capture-time drain covers.
_GRAPH_SLOTS = 2
_EAGER_SLOT = 2
_SLOT_COUNT = 3
# One B64 hidden state is 256 KiB in BF16. The original 2 MiB allocation
# accommodates all three independently aligned slots; Notify ordering is unchanged.
_SLOT_STRIDE = 256 * 1024
assert _SLOT_COUNT * _SLOT_STRIDE <= _ALLOCATION_BYTES
assert _MAX_ELEMENTS * 2 <= _SLOT_STRIDE

_INSTANCES: list["PeerAllReduce"] = []
_INSTANCES_LOCK = threading.Lock()


def note_graph_capture() -> None:
    """Mark the start of graph capture so each graph drains outstanding reads.

    Capture sites call this before recording a graph that may contain peer
    collectives. Every captured graph then begins with one drain handshake,
    which proves both ranks finished reading both ring slots before the graph
    overwrites them. The call is a no-op when peer all-reduce is not enabled.
    """
    with _INSTANCES_LOCK:
        instances = list(_INSTANCES)
    for instance in instances:
        instance.begin_graph_capture()


_active_graph_get = None
_stream_capturing = None


def _in_graph_capture() -> bool:
    """True while a graph is being recorded; false during eager execution."""
    global _active_graph_get, _stream_capturing
    if _active_graph_get is None:
        try:
            from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH

            _active_graph_get = _ACTIVE_GRAPH.get
        except ImportError:
            _active_graph_get = False
    if _active_graph_get is not False and _active_graph_get() is not None:
        return True
    if _stream_capturing is None:
        _stream_capturing = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", False)
    return bool(_stream_capturing and _stream_capturing())


class PeerAllReduce:
    """Two-rank full-precision SUM over IPC memory with CANN Notify ordering."""

    def __init__(self, cpu_group: dist.ProcessGroup) -> None:
        self.rank = dist.get_rank(cpu_group)
        self.device = torch.npu.current_device()
        identities = [None, None]
        dist.all_gather_object(identities, (socket.gethostname(), self.device), group=cpu_group)
        if identities[0][0] != identities[1][0] or identities[0][1] == identities[1][1]:
            raise ValueError("enable_peer_all_reduce requires two distinct devices on the same host")
        self.lib = ctypes.CDLL("libascendcl.so")
        pointer = ctypes.c_void_p
        signatures = {
            "aclrtMalloc": [ctypes.POINTER(pointer), ctypes.c_size_t, ctypes.c_int],
            "aclrtIpcMemGetExportKey": [pointer, ctypes.c_size_t, pointer, ctypes.c_size_t, ctypes.c_uint64],
            "aclrtIpcMemImportByKey": [ctypes.POINTER(pointer), ctypes.c_char_p, ctypes.c_uint64],
            "aclrtCreateNotify": [ctypes.POINTER(pointer), ctypes.c_uint64],
            "aclrtNotifyGetExportKey": [pointer, pointer, ctypes.c_size_t, ctypes.c_uint64],
            "aclrtNotifyImportByKey": [ctypes.POINTER(pointer), ctypes.c_char_p, ctypes.c_uint64],
            "aclrtRecordNotify": [pointer, pointer],
            "aclrtWaitAndResetNotify": [pointer, pointer, ctypes.c_uint32],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int
        self.local = pointer()
        # ACL_MEM_MALLOC_HUGE_FIRST_P2P: IPC-exportable peer allocation.
        self._check(self.lib.aclrtMalloc(ctypes.byref(self.local), _ALLOCATION_BYTES, 3), "allocate")
        memory_key = ctypes.create_string_buffer(_KEY_BYTES)
        self._check(
            self.lib.aclrtIpcMemGetExportKey(
                self.local, _ALLOCATION_BYTES, memory_key, _KEY_BYTES, _MEM_DISABLE_PID_VALIDATION
            ),
            "export memory",
        )
        # One arrival pair per slot, one shared drain pair, one eager
        # read-complete pair.
        self.local_notifies, notify_keys = self._create_notifies(_SLOT_COUNT + 2)
        payloads = [None, None]
        dist.all_gather_object(payloads, (memory_key.value, notify_keys), group=cpu_group)
        remote_key, remote_notify_keys = payloads[1 - self.rank]
        self.remote = pointer()
        self._check(
            self.lib.aclrtIpcMemImportByKey(ctypes.byref(self.remote), remote_key, _MEM_ENABLE_PEER_ACCESS),
            "import memory",
        )
        self.remote_notifies = []
        for key in remote_notify_keys:
            notify = pointer()
            self._check(
                self.lib.aclrtNotifyImportByKey(ctypes.byref(notify), key, _NOTIFY_ENABLE_PEER_ACCESS),
                "import notify",
            )
            self.remote_notifies.append(notify)
        self._drain_slot = _SLOT_COUNT
        self._read_done_slot = _SLOT_COUNT + 1
        self._graph_slot = 0
        self._drain_pending = False
        self._local_address = self.local.value
        self._remote_address = self.remote.value
        self._native_m3_sum = None
        from vllm_ascend.ascend_config import get_ascend_config

        try:
            native_sum_enabled = get_ascend_config().enable_small_query_native_peer_sum
        except RuntimeError:
            native_sum_enabled = False  # Standalone original communicator needs no model config.
        if native_sum_enabled:
            from vllm_ascend.ops.small_query_peer_sum import initialize_small_query_peer_sum

            self._native_m3_sum = initialize_small_query_peer_sum(torch.device("npu", self.device))
        peer_pending.set_materializer(self._materialize_pair)
        with _INSTANCES_LOCK:
            _INSTANCES.append(self)

    @staticmethod
    def _materialize_pair(local_address: int, remote_address: int, output: torch.Tensor) -> None:
        """Reduce a claimed peer partial into its own buffer (fallback path)."""
        sum_peer_inputs(local_address, remote_address, output)

    def _create_notifies(self, count: int):
        notifies = []
        keys = []
        for _ in range(count):
            notify = ctypes.c_void_p()
            key = ctypes.create_string_buffer(_KEY_BYTES)
            self._check(self.lib.aclrtCreateNotify(ctypes.byref(notify), 0), "create notify")
            self._check(
                self.lib.aclrtNotifyGetExportKey(notify, key, _KEY_BYTES, _NOTIFY_DISABLE_PID_VALIDATION),
                "export notify",
            )
            notifies.append(notify)
            keys.append(key.value)
        return notifies, keys

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code:
            raise RuntimeError(f"PeerAllReduce {operation}: ACL error {code}")

    def supports(self, tensor: torch.Tensor) -> bool:
        return (
            tensor.device.type == "npu"
            and tensor.device.index == self.device
            and tensor.dtype == torch.bfloat16
            and tensor.is_contiguous()
            and 1 <= tensor.numel() <= _MAX_ELEMENTS
        )

    def begin_graph_capture(self) -> None:
        """Arm the drain handshake for the graph that is about to be recorded."""
        self._drain_pending = True

    def _stream(self) -> ctypes.c_void_p:
        # npu_stream calls NPUStream::stream(), flushing the host task queue.
        # Acquire it AFTER each Triton launch; caching it would allow Notify
        # to pass a still-queued publication when TASK_QUEUE_ENABLE=1.
        return ctypes.c_void_p(torch.npu.current_stream().npu_stream)

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        output = torch.empty_like(tensor)
        if _in_graph_capture():
            local_address, remote_address = self._published_in_graph(tensor)
        else:
            local_address, remote_address = self._published_eager(tensor)
        if self._native_m3_sum is not None and _in_graph_capture() and tensor.shape == (3, 2048):
            self._native_m3_sum.sum_into(local_address, remote_address, output)
        else:
            sum_peer_inputs(local_address, remote_address, output)
        if not _in_graph_capture():
            self._read_done_eager()
        return output

    def reduce_deferred(self, tensor: torch.Tensor) -> torch.Tensor:
        """Publish a single-token TP partial for the fused reader that follows.

        Only call sites whose next kernel is the fused HC reader may defer: the
        returned tensor still holds the local partial, and the reader adds the
        peer copy in its own load path. Callers must fall back to
        :meth:`all_reduce` for every other shape or layout.
        """
        if _in_graph_capture():
            local_address, remote_address = self._published_in_graph(tensor)
        else:
            local_address, remote_address = self._published_eager(tensor)
        previous = peer_pending.register_pending(tensor, local_address, remote_address)
        if previous is not None:
            raise RuntimeError("peer partial was not consumed by its fused reader")
        return tensor

    def can_defer(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` is a single-token block partial this rank defers."""
        width = peer_pending.block_width()
        return (
            _in_graph_capture()
            and width > 0
            and tensor.ndim == 2
            and tensor.shape[0] == 1
            and tensor.shape[1] == width
            and self.supports(tensor)
        )

    def _published_in_graph(self, tensor: torch.Tensor) -> tuple[int, int]:
        slot = self._graph_slot
        self._graph_slot = (slot + 1) % _GRAPH_SLOTS
        stream = self._stream()
        if self._drain_pending:
            # Both ranks record here at the same graph position. The peer's
            # record follows every read it issued before this graph, so the
            # wait proves both ring slots are free for this replay.
            self._drain_pending = False
            self._check(self.lib.aclrtRecordNotify(self.remote_notifies[self._drain_slot], stream), "drain record")
            self._check(
                self.lib.aclrtWaitAndResetNotify(self.local_notifies[self._drain_slot], stream, _WAIT_TIMEOUT_MS),
                "drain wait",
            )
        offset = slot * _SLOT_STRIDE
        publish_peer_input(tensor, self._local_address + offset)
        stream = self._stream()
        self._check(self.lib.aclrtRecordNotify(self.remote_notifies[slot], stream), "publish arrival")
        self._check(
            self.lib.aclrtWaitAndResetNotify(self.local_notifies[slot], stream, _WAIT_TIMEOUT_MS), "wait arrival"
        )
        return self._local_address + offset, self._remote_address + offset

    def _published_eager(self, tensor: torch.Tensor) -> tuple[int, int]:
        slot = _EAGER_SLOT
        offset = slot * _SLOT_STRIDE
        publish_peer_input(tensor, self._local_address + offset)
        stream = self._stream()
        self._check(self.lib.aclrtRecordNotify(self.remote_notifies[slot], stream), "publish arrival")
        self._check(
            self.lib.aclrtWaitAndResetNotify(self.local_notifies[slot], stream, _WAIT_TIMEOUT_MS), "wait arrival"
        )
        return self._local_address + offset, self._remote_address + offset

    def _read_done_eager(self) -> None:
        stream = self._stream()
        self._check(self.lib.aclrtRecordNotify(self.remote_notifies[self._read_done_slot], stream), "publish read completion")
        self._check(
            self.lib.aclrtWaitAndResetNotify(
                self.local_notifies[self._read_done_slot], stream, _WAIT_TIMEOUT_MS
            ),
            "wait read completion",
        )
