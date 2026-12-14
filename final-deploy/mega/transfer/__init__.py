"""Queue a verification prefix backup or publish one verified row."""

import torch


class Commit:
    STAGING_BYTES = 124 << 20

    @classmethod
    def allocate(cls, device):
        """Allocate once, before the runner profiles available KV capacity."""
        return torch.empty(cls.STAGING_BYTES, dtype=torch.uint8, device=device)

    def __init__(self, bridge, draft_ring, staging=None):
        torch.ops.load_library("/deployment/cache/mega/transfer/libmega_transfer.so")
        self.op = torch.ops.qwen4_transfer.commit
        self.ordered_stream = torch.ops.qwen4_transfer.ordered_stream
        self.device = draft_ring.device
        if staging is None:
            staging = self.allocate(self.device)
        if (staging.device != self.device or staging.dtype != torch.uint8
                or not staging.is_contiguous() or staging.numel() < self.STAGING_BYTES
                or staging.data_ptr() % 32):
            raise ValueError("Expected a contiguous aligned Mega staging allocation")
        self.staging = staging
        self.alternate = False
        self.banks = [staging.data_ptr() + 256 + layer * 8 * 262144 * 2 for layer in range(30)]
        saved = staging.view(-1)[:32].view(torch.int32).view(2, 4)
        self._emitted = (saved[:1], saved)
        self._size = self._count = 0
        self.error = torch.zeros((40, 16), dtype=torch.int32, device=self.device)
        self.draft_ring = draft_ring
        self.window = bridge.window
        self.fields = [(n, "non_spec_state_indices_tensor") for n in bridge.gdn]
        self.fields.append((bridge.ple, "state_indices_tensor"))
        for main, raw, index in zip(bridge.main, bridge.raw, bridge.compressed):
            self.fields.extend(((main, "slot_mapping"), (raw, "slot_mapping"),
                                (index, "slot_mapping"), (index, "block_table")))
        self.templates = [self._template(bridge, size) for size in (1, 2)]
        self._plans = [torch.empty((42, 40), dtype=torch.int64, device=self.device) for _ in (1, 2)]
        self.bound = [None, None]
        self._live = [None, None]

    def _template(self, bridge, size):
        """Bind the immutable cache views after vLLM finishes allocating its pool."""
        state = bridge.states[size - 1]
        rows = [[0] * 40 for _ in range(42)]
        def window(desc, cache, ring):
            if (cache.dtype != torch.bfloat16 or
                    cache.stride()[1:] not in ((cache.size(2), 1), (1, cache.size(1)))):
                raise ValueError(f"Unexpected convolution layout {cache.shape}, {cache.stride()}")
            desc[3:9] = [cache.size(0), ring.data_ptr(), cache.data_ptr(), *cache.stride()]
        for j, (conv, ssm) in enumerate(bridge._recurrent):
            if not ssm[0].is_contiguous() or ssm.size(0) != conv.size(0):
                raise ValueError("Invalid GDN page layout")
            window(rows[j], conv, state.conv[j])
            src = state.checkpoints[j] if size == 1 else state.gdn[j]
            rows[j][12] = self.banks[j]
            rows[j][9:12] = [src.data_ptr(), ssm.data_ptr(), ssm.stride(0)]
        window(rows[30], bridge._ple, state.ple)
        for j, (raw, pos, comp) in enumerate(bridge._index):
            k, v, _, _, block, stride = bridge._pages[j]
            desc = rows[31 + j]
            desc[35] = self.window
            for i, x in enumerate((k, raw, comp)):
                desc[i * 4 + 3] = x.size(0) * x.size(1)
            index = state.index[j] if size == 1 else state.qsa[j]
            desc[12:20] = [state.kv[j].data_ptr(), state.raw[j].data_ptr(), index.data_ptr(),
                           0 if size == 1 else index.stride(0), k.data_ptr(), v.data_ptr(), block, stride]
            desc[20:24] = [raw.data_ptr(), raw.stride(0), raw.stride(1), raw.size(1)]
            if pos is not None:
                desc[24:27] = [pos.data_ptr(), pos.stride(0), pos.stride(1)]
            desc[27:31] = [comp.data_ptr(), comp.stride(0), comp.stride(1), comp.size(1)]
        rows[41][:3] = [state.draft.data_ptr(), self.draft_ring.data_ptr(), self.draft_ring.size(0)]
        return rows

    def _plan(self, md, size):
        # Several layers can share one builder. Never assume adjacent GDN
        # layers share slots, or that all scheduler steps use the same buffers.
        unique = {}
        signature = []
        for name, field in self.fields:
            x = getattr(md[name], field)
            key = id(x)
            if key not in unique:
                if x.dtype not in (torch.int32, torch.int64) or x.device != self.device or x.size(0) < size:
                    raise ValueError(f"Invalid {name}.{field} tensor")
                if field == "block_table":
                    if x.ndim != 2 or x.dtype != torch.int32:
                        raise ValueError("Expected int32 compressed page table")
                    unique[key] = (x.data_ptr(), x.stride(0), x.stride(1), x.size(1))
                else:
                    unique[key] = (x.data_ptr(), x.stride(0) * x.element_size(), x.element_size())
            signature.append(unique[key])
        previous = self.bound[size - 1]
        if previous is not None and previous[0] == signature:
            return previous[1]
        rows = self.templates[size - 1]
        for i in range(31):
            rows[i][:3] = signature[i]
        for j in range(10):
            desc = rows[31 + j]
            start = 31 + j * 4
            for m in range(3):
                desc[m * 4:m * 4 + 3] = signature[start + m]
            desc[31:35] = signature[start + 3]
        # Plan rewrites and launches share one ordered stream. A new pinned
        # source is needed only when the addresses or strides change.
        host = torch.tensor(rows, dtype=torch.int64, pin_memory=True)
        plan = self._plans[size - 1]
        plan.copy_(host, non_blocking=True)
        self.bound[size - 1] = signature, plan
        return plan

    def _resolve(self, md, size, delta):
        if delta and self._live[size - 1] is md:
            return self.bound[size - 1][1]
        plan = self._plan(md, size)
        self._live[size - 1] = md
        return plan

    def stage(self, md, size, delta, count, emitted, accepted=None):
        """Save one prefix and expose only its main K/V on the same owned page."""
        if size not in (1, 2) or count not in (2, 3, 4) or not 0 <= delta <= self.window - count:
            raise ValueError("Invalid Mega staging prefix or page offset")
        if (emitted.device != self.device or emitted.dtype != torch.int32
                or emitted.shape != (size, 4) or not emitted.is_contiguous()):
            raise ValueError("Expected a contiguous [batch, 4] int32 receipt")
        if accepted is not None and (accepted.device != self.device or accepted.dtype != torch.int32
                                     or accepted.numel() != size or not accepted.is_contiguous()):
            raise ValueError("Expected contiguous int32 acceptance counts")
        plan = self._resolve(md, size, delta)
        self.op(plan, self.error, size, 0, delta, 0, 0, 0, 0,
                accepted, emitted, None, self.staging, count, True, False, False)
        self._size, self._count = size, count
        return self._emitted[size - 1]

    def __call__(self, batch, md, lengths, row, delta, emitted, sampled, staged=False, defer=False):
        size = len(lengths)
        if staged and (size != self._size or
                       (not isinstance(row, torch.Tensor) and not 0 <= row < self._count)):
            raise ValueError("Verification row is outside the saved prefix")
        offset = batch.idx_mapping_np
        device_row = row if isinstance(row, torch.Tensor) else None
        if device_row is not None:
            if row.device != self.device or row.dtype != torch.int32 or row.numel() != 1:
                raise ValueError("Expected one device int32 row")
            row = 0
        if emitted is not None or sampled is not None:
            for x, width, dtype in ((emitted, 4, torch.int32), (sampled, 1, torch.int64)):
                if (x is None or x.device != self.device or x.dtype != dtype
                        or x.numel() != size * width or not x.is_contiguous()):
                    raise ValueError("Invalid sampling tensors")
        plan = self._resolve(md, size, delta)
        self.op(plan, self.error, size, row, delta,
                lengths[0], lengths[-1], int(offset[0]), int(offset[size - 1]),
                device_row, emitted, sampled, self.staging if staged else None,
                self._count if staged else 0, False, self.alternate and size == 1, defer)

    def check(self):
        codes = [r[0] for r in self.error.tolist()]
        if any(codes):
            raise RuntimeError(f"Invalid Mega commit metadata, AIV status {codes}")
