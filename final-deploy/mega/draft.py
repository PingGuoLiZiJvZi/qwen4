"""DFlash2 history across vLLM graph steps and B1/B2 verification."""
import torch
import torch.nn.functional as F


WINDOW = 2048


def _dense(packed):
    """Undo b2.program.pack once, before any requests arrive."""
    n, k, rows, cols = packed.shape
    return packed.transpose(1, 2).reshape(n * rows, k * cols)


def _norm(x, weight):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight).bfloat16()


def _initial(kernel):
    """Run B1's draft commands on an already committed history."""
    from .b1.kernel import Program

    program = Program(kernel.rank, kernel.library)
    # D1 is already in the ring. Redirect the context side of qkv_prepare
    # to scratch, leaving its four self queries and the real gather unchanged.
    spare = torch.empty_like(kernel.state.draft[0])
    zeros = torch.zeros_like(kernel.scratch["ctx_kv"])
    program.tensors.extend((spare, zeros))
    stages = {offset: name for name, offset in kernel.ranges}
    first = next(offset for name, offset in kernel.ranges if name == "D0")
    for j in range(first, kernel.size):
        if j in stages:
            stage = stages[j]
        if stage == "D1":
            continue
        op = kernel.ops[j].copy()
        if op[0] == 27:
            op[10], op[11] = zeros.data_ptr(), spare.data_ptr()
        program.ops.append(op)
    # Balance the two alternating TP buffers at the program boundary.
    program.add(9, kernel.peer.ptr, kernel.peer.remote)
    program.freeze()
    return program


class Draft:
    def __init__(self, w, b1, b2):
        self.b1, self.b2 = b1, b2
        self.rope = b1.rope[128]
        self.ring = b1.state.draft.new_empty((64, 5, WINDOW, 2, 128))
        fc, gamma = w["context"]
        self.fc, self.gamma = _dense(fc), gamma.float()
        layers = [w[f"draft{i}"] for i in range(5)]
        self.kv = _dense(torch.cat([layer[2] for layer in layers]))
        self.kn = torch.stack([layer[5] for layer in layers]).float()
        self.initial = _initial(b1)

    def begin(self, slot):
        # A prefix-cache hit can leave a gap before the first observed row.
        self.ring[int(slot)].zero_()

    def observe(self, batch, aux, eligible):
        """Project only live rows of eligible requests, ignoring graph padding."""
        spans = []
        for lane, req in enumerate(batch.req_ids):
            if req not in eligible:
                continue
            start, stop = map(int, batch.query_start_loc_np[lane:lane + 2])
            n = min(stop - start, WINDOW)
            if n > 0:
                pos = int(batch.num_computed_tokens_np[lane]) + stop - start - n
                spans.append((int(batch.idx_mapping_np[lane]), stop - n, pos, n))
        if not spans:
            return
        if aux is None or len(aux) != 5:
            raise ValueError("DFlash2 requires the five Qwen4 HC inputs")

        # Batch both linear operations across requests. The five layers share
        # the same context input, so one output matrix covers all K/V pairs.
        pieces = [torch.cat([x[start:start + n] for x in aux], -1)
                  for _, start, _, n in spans]
        positions = [self.rope[pos:pos + n] for _, _, pos, n in spans]
        features = pieces[0] if len(spans) == 1 else torch.cat(pieces)
        rope = positions[0] if len(spans) == 1 else torch.cat(positions)
        context = _norm(F.linear(features, self.fc), self.gamma)
        kv = F.linear(context, self.kv).view(-1, 5, 2, 128)
        k = kv[:, :, 0]
        # D1 rounds after K norm. Neox rotation then uses FP32 arithmetic.
        a, b = _norm(k, self.kn).float().chunk(2, -1)
        c, s = rope.float().unsqueeze(1).chunk(2, -1)
        k.copy_(torch.cat((a * c - b * s, b * c + a * s), -1))
        rows = kv.transpose(0, 1)
        offset = 0
        for slot, _, pos, n in spans:
            at = pos % WINDOW
            first = min(n, WINDOW - at)
            self.ring[slot, :, at:at + first].copy_(rows[:, offset:offset + first])
            if first < n:
                self.ring[slot, :, :n - first].copy_(rows[:, offset + first:offset + n])
            offset += n

    def seed(self, batch, lengths):
        """Start from each request's committed prefix and its live anchor."""
        size = len(batch.req_ids)
        if size not in (1, 2) or len(lengths) != size:
            raise ValueError("Expected B1 or B2 committed lengths")
        single = self.b1.step
        single.accepted.zero_()
        if size == 2:
            pair = self.b2.bound
            pair.accepted.zero_()
        stream = torch.npu.current_stream(self.b1.device)
        self.initial.stream = stream.npu_stream
        for lane, length in enumerate(lengths):
            end = int(length)
            if not 1 <= end <= len(self.rope) - 4:
                raise ValueError("Expected a committed prefix and space for four queries")
            n = min(end, WINDOW)
            history = self.ring[int(batch.idx_mapping_np[lane]), :, :n]
            self.b1.state.draft[:, :n].copy_(history)
            single.lengths.fill_(end)
            single.ids[0, :1].copy_(batch.input_ids[lane:lane + 1])
            if size == 2:
                pair.state.draft[:, lane, :n].copy_(history)
                pair.lengths[lane].fill_(end)
            # TASK_QUEUE_ENABLE may still hold the Torch writes on the host.
            # Flush before bypassing that queue with the direct ACL launch.
            stream.synchronize()
            self.initial.run()
            if size == 2:
                pair.ids[lane].copy_(single.ids[0])

    def commit(self, batch, lengths):
        """Publish exactly the vLLM row at each pre-commit absolute length."""
        size = len(batch.req_ids)
        if size not in (1, 2) or len(lengths) != size:
            raise ValueError("Expected B1 or B2 committed lengths")
        for lane, length in enumerate(lengths):
            pos = int(length) % WINDOW
            row = (self.b1.state.draft[:, pos] if size == 1
                   else self.b2.bound.state.draft[:, lane, pos])
            self.ring[int(batch.idx_mapping_np[lane]), :, pos].copy_(row)
