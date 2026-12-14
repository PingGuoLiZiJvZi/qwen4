"""Worker-private Ascend IPC mailboxes. Their lifetime is the TP group lifetime."""
import ctypes as c

import acl
import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group


def check(code):
    if code:
        raise RuntimeError(f"Ascend IPC error {code}")


def exchange(rank, size):
    group = get_tp_group().cpu_group
    if dist.get_world_size(group) != 2 or dist.get_rank(group) != rank:
        raise RuntimeError("Mega requires local TP2")
    local, rc = acl.rt.malloc(size, 3)
    check(rc)
    check(acl.rt.memset(local, size, 0, size))
    lib = c.CDLL("libascendcl.so")
    key = c.create_string_buffer(65)
    check(lib.aclrtIpcMemGetExportKey(c.c_void_p(local), c.c_size_t(size), key,
                                      c.c_size_t(len(key)), c.c_uint64(1)))
    keys = [None, None]
    dist.all_gather_object(keys, key.value, group=group)
    remote = c.c_void_p()
    check(lib.aclrtIpcMemImportByKey(c.byref(remote), keys[1-rank], c.c_uint64(1)))
    dist.barrier(group)
    return local, remote.value


class Links:
    STRIDE = 32768 + 64
    COUNT = 95

    def __init__(self, rank):
        self.epochs = [0, 0]
        self.rank = rank
        local, remote = exchange(rank, self.STRIDE * self.COUNT + 64)
        self.pages = (remote, local) if rank else (local, remote)

    def status(self):
        error = c.c_int()
        check(acl.rt.memcpy(c.addressof(error), 4, self.pages[self.rank], 4, 2))
        if error.value:
            raise RuntimeError(f"Mega B2 failed, rank {self.rank}, code {error.value}")


class Peer:
    def __init__(self, rank):
        self.rank = rank
        self.ptr, self.remote = exchange(rank, 64 + 2 * 16384)
        self.index = 0

    def slots(self):
        offset = 64 + (self.index % 2) * 16384
        return self.ptr + offset, self.remote + offset

    def publish(self, program):
        program.add(9, self.ptr, self.remote)
        self.index += 1

    def reduce(self, program, output):
        local, remote = self.slots()
        self.publish(program)
        program.add(10, local, remote, output)

    def status(self):
        out = torch.empty(3, dtype=torch.int32)
        check(acl.rt.memcpy(out.data_ptr(), 12, self.ptr, 12, 2))
        if out[2]:
            raise ValueError("invalid B1 tokens, accepted prefix or history length")
        if out[1]:
            raise RuntimeError(f"TP2 timeout at exchange {out[1]}")
        return int(out[0])

