"""Greedy TP2 decode alongside vLLM's ordinary one-token scheduler."""
import logging
import acl
from pathlib import Path

import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from .b1.kernel import B1
from .b1.state import State
from .b2.kernel import B2, MAX_LEN, make_step
from .b2.weights import Checkpoint, weights
from .bridge import Bridge
from .draft import Draft
from .engram import pointers_for
from .ipc import Links, Peer, check
from .transfer import Commit

LOG = logging.getLogger("vllm.mega")
LIB = Path("/deployment/cache/mega")


def greedy(req):
    """Only target-argmax requests can consume winners directly."""
    p = req.sampling_params
    return (p is not None and p.temperature == 0 and not req.mm_features
            and p.logprobs is None and p.prompt_logprobs is None
            and not p.frequency_penalty and not p.presence_penalty and p.repetition_penalty == 1
            and not p.logit_bias and not p.allowed_token_ids and not p.bad_words
            and p.structured_outputs is None and not p.logprob_token_ids
            and getattr(p, "thinking_token_budget", None) is None
            and not getattr(p, "extra_args", None))


class VerifiedOutput(AsyncModelRunnerOutput):
    """The round receipt already contains this row on the host."""
    def __init__(self, requests, tokens):
        self.output = ModelRunnerOutput(req_ids=list(requests), sampled_token_ids=tokens)

    def get_output(self):
        return self.output

    def get_kv_connector_output(self):
        return None


class Mega:
    def __init__(self, runner):
        self.runner = runner
        rank = self.rank = torch.npu.current_device()
        self.device = torch.device("npu", rank)
        before = torch.npu.memory_allocated()
        backbone, = [m for m in runner.get_model().modules()
                     if type(m).__name__ == "AscendQwen4ExpModel"]
        backbone._set_aux_hidden_state_layers((20, 24, 28, 32, 36))
        runner.use_aux_hidden_state_outputs = True
        owners = [m._ascend_bf16_expert_nz_owner for m in backbone.modules()
                  if hasattr(m, "_ascend_bf16_expert_nz_owner")]
        pointers = pointers_for(backbone.layers[1].ple.ple_embedding.ngram_embedding)
        w = dict(weights(Checkpoint(), rank, self.device, owners))
        second = make_step(rank, [[0]*4]*2, [0, 0], MAX_LEN)
        first = State(rank, MAX_LEN, second.state)
        self.b1 = B1(rank, first, Peer(rank), library=LIB / "b1/libmega_b1.so")
        self.b1.build(w, pointers)
        self.b2 = B2(rank, Links(rank), LIB / "b2/libmega_b2.so")
        self.b2.rope = self.b1.rope
        self.b2.bind(second, w, pointers)
        self.draft = Draft(w, self.b1, self.b2)
        self.bridge = None
        self.eligible = set()
        self.minimum = {}
        self.ends = {}
        self.context = self.ready = self.inflight = None
        self.staging = Commit.allocate(self.device)
        self.receipt = torch.empty((2, 8), dtype=torch.int32, pin_memory=True)
        self.received = torch.npu.Event()
        self.notice = torch.empty(16, dtype=torch.int32, pin_memory=True)
        self.codes = torch.empty((40, 16), dtype=torch.int32, pin_memory=True)
        self.saved = self.deferred = None
        self.bank = False
        self.ones = torch.ones(2, device=self.device, dtype=torch.int32)
        self.zeros = torch.zeros_like(self.ones)
        self.sampled = torch.empty((2, 1), device=self.device, dtype=torch.int64)
        self.next_batch = self.output = self.last_route = None
        self.row = self.count = 0
        self.hidden = torch.zeros((2, 2048), device=self.device, dtype=torch.bfloat16)
        extra = torch.npu.memory_allocated() - before
        runner.model_memory_usage += extra
        LOG.info("Mega TP%d ready, %d shared expert layers, %.3f GiB extra", rank, len(owners), extra / 2**30)

    def _bind(self):
        # vLLM allocates its final paged KV pool only after profiling.
        self.bridge = Bridge(self.runner, self.b1.state, self.b2.bound.state,
                             self.draft.ring, self.staging)
        for kernel, opcode in ((self.b1, 28), (self.b2, 31)):
            ops = [op for op in kernel.ops if op[0] == opcode and (opcode == 31 or op[5] == 256)]
            for op, page in zip(ops, self.bridge.pages(), strict=True):
                k, v, table, width, block, stride = page
                op[6:12] = [k.data_ptr(), v.data_ptr(), table.data_ptr(), width, block, stride]
            # Only pointer fields change. The B2 instruction stream is already fused.
            cmd = self.b1.commands if kernel is self.b1 else self.b2.cmd
            cmd.copy_(torch.tensor(kernel.ops, dtype=cmd.dtype))

        self._bind_checkpoints()

    def _bind_checkpoints(self):
        # Two immutable command streams share all B1 weights and attention
        # pages. The input bank remains valid while the next round runs.
        self.bank = False
        self.streams = []
        for source in (False, True):
            ops = [op.copy() for op in self.b1.ops]
            gdn = [op for op in ops if op[0] == 18]
            for op, other in zip(gdn, self.bridge.transfer.banks, strict=True):
                op[2], op[6] = (other, op[2]) if source else (op[2], other)
            self.streams.append(torch.tensor(ops, device=self.device, dtype=torch.int64))

    def _dispatch(self, kernel, step):
        if kernel is self.b1:
            kernel.address = self.streams[self.bank].data_ptr()
            self.bank = not self.bank
        kernel.launch(step)

    def _flush(self):
        if self.deferred is not None:
            batch, md, lengths, row, delta = self.deferred
            self.bridge.advance(batch, md, lengths, row, delta, staged=self.saved is not None)
            self.deferred = None

    def update(self, schedule):
        if self.deferred and (schedule.kv_cache_block_copies or schedule.new_block_ids_to_zero
                              or not schedule.total_num_scheduled_tokens):
            self._flush()
        finished = schedule.finished_req_ids.union(schedule.preempted_req_ids or ())
        if self.context and (finished.intersection(self.context[0].req_ids)
                or any(req.req_id in self.context[0].req_ids for req in schedule.scheduled_new_reqs)):
            self._leave()
        for key in finished:
            self.eligible.discard(key)
            self.minimum.pop(key, None)
            self.ends.pop(key, None)
        for req in schedule.scheduled_new_reqs:
            key = req.req_id
            self.eligible.discard(key)
            self.minimum.pop(key, None)
            self.ends.pop(key, None)
            if greedy(req):
                self.eligible.add(key)
                p = req.sampling_params
                self.ends[key] = req.prompt_len + (p.max_tokens or MAX_LEN)
                if p.min_tokens and p.all_stop_token_ids:
                    self.minimum[key] = (req.prompt_len + p.min_tokens, p.all_stop_token_ids)
                self.draft.begin(self.runner.req_states.req_id_to_index[key])
            if self.next_batch and key in self.next_batch[0]:
                self.next_batch = None

    def _route(self, mode, batch, padded, accepted=None):
        route = mode, batch.num_reqs, batch.num_tokens, padded
        if self.rank == 0 and route != self.last_route:
            LOG.info("QWEN4_ROUTE mode=%s requests=%d tokens=%d padded=%d accepted=%s", *route, accepted)
            self.last_route = route

    def _leave(self):
        self._flush()
        self.bank = False
        if self.inflight:
            ids, _ = self.inflight
            torch.npu.current_stream().synchronize()
            (self.b1.peer if len(ids) == 1 else self.b2.links).status()
            self.inflight = None
        if self.context:
            self.bridge.check()
        self.saved = None
        self.context = self.next_batch = None

    def observe(self, batch, desc, aux):
        if self.output is None:
            self._leave()
            self._route(desc.cg_mode.name, batch, desc.num_tokens)
            self.draft.observe(batch, aux, self.eligible)

    def _start(self, kernel, step):
        # The descriptors use a raw ACL launch. Finish queued writes to the
        # previous round's slots and pages before dispatch.
        stream = torch.npu.current_stream()
        stream.synchronize()
        kernel.stream = stream.npu_stream
        self._dispatch(kernel, step)

    def _receive(self, kernel, step, ids, lengths, batch, delta):
        # allocate_round places the two aligned int32 rows consecutively.
        # One small D2H receipt covers both accepted counts and all token IDs.
        if step.accepted.data_ptr() != step.emitted.data_ptr() + 32:
            raise RuntimeError("Invalid Mega receipt layout")
        # Back up only rows the verifier accepted. Queue both the backup
        # and the receipt before the host waits, covering the same interval.
        stream = torch.npu.current_stream()
        transfer = self.bridge.transfer
        transfer.alternate = self.bank
        # The previous launch precedes these D2H reads on the same stream.
        mailbox = kernel.peer.ptr if kernel is self.b1 else kernel.links.pages[self.rank]
        check(acl.rt.memcpy_async(self.notice.data_ptr(), 64, mailbox, 64, 2, kernel.stream))
        check(acl.rt.memcpy_async(self.receipt.data_ptr(), 64, step.emitted.data_ptr(),
                                  64, 2, kernel.stream))
        if delta and all(n % self.bridge.window <= self.bridge.window - 4 and n + 4 <= MAX_LEN - 8 and n + 5 < self.ends[key]
                         for key, n in zip(ids, lengths)):
            self.saved = transfer.stage(self.context[1], len(ids), delta, 4,
                                        step.emitted, step.accepted)
        self.codes.copy_(transfer.error, non_blocking=True)
        if self.saved is not None:
            # Flush PTA submissions, then enqueue the next round behind this
            # event. Only the completed round is needed to reply to vLLM.
            self.received.record(stream)
            kernel.stream = transfer.ordered_stream(transfer.error)
            self._dispatch(kernel, step)
            self.received.synchronize()
        else:
            stream.synchronize()
        data, counts = self.receipt.tolist()
        status = self.notice.tolist()
        if any(status[1:3] if len(ids) == 1 else status[:1]):
            raise RuntimeError(f"Invalid Mega peer status {status[:3]}")
        if any(v[0] for v in self.codes.tolist()):
            raise RuntimeError(f"Invalid Mega commit status {self.codes[:, 0].tolist()}")
        accepted = counts[:len(ids)]
        if not all(0 <= n <= 3 for n in accepted):
            raise RuntimeError(f"Invalid Mega acceptance {accepted}")
        self._route(f"MEGA_B{len(ids)}", batch, len(ids), accepted)
        self.tokens = data
        self.row, self.count = 0, min(accepted) + 1
        self.keep = min(accepted) == max(accepted)
        if self.saved is not None:
            if not self.keep:
                raise RuntimeError("Both lanes must advance by the same prefix")
            self.inflight = ids, [n + self.count for n in lengths]
        self.masked_row = self.count
        for lane, req in enumerate(ids):
            if req in self.minimum:
                until, forbidden = self.minimum[req]
                for j in range(self.masked_row):
                    if lengths[lane] + j + 1 < until and data[4 * lane + j] in forbidden:
                        self.masked_row = j
                        break

    def _step(self, size):
        return (self.b1, self.b1.step) if size == 1 else (self.b2, self.b2.bound)

    def _verify(self, ids, lengths, batch, delta=0):
        if self.row == self.count:
            kernel, step = self._step(len(ids))
            self.saved = None
            if self.inflight != (ids, lengths):
                self._start(kernel, step)
            self.inflight = None
            self._receive(kernel, step, ids, lengths, batch, delta)
        return self.row < self.masked_row

    def _advance(self, ids, lengths):
        self.row += 1
        self.next_batch = ((ids, [n + 1 for n in lengths])
                           if self.row < self.count or self.keep else None)

    def continue_decode(self, schedule):
        if self._continue(schedule):
            return True
        # Before vLLM prepares new metadata, publish the short prefix if
        # scheduling interrupted a group of already verified tokens.
        self._flush()
        return False

    def _continue(self, schedule):
        """Skip rebuilding unchanged attention and sampling metadata.

        The scheduler has already applied block-table updates. A different
        request set, a new page, or a copy requires a fresh vLLM preparation.
        """
        if self.context is None or self.next_batch is None:
            return False
        ids, lengths = self.next_batch
        batch, md, base, mapping = self.context
        cached = schedule.scheduled_cached_reqs
        scheduled = schedule.num_scheduled_tokens
        size = len(ids)
        if (schedule.scheduled_new_reqs or schedule.finished_req_ids
                or schedule.preempted_req_ids or schedule.kv_cache_block_copies
                or schedule.new_block_ids_to_zero or schedule.scheduled_spec_decode_tokens
                or schedule.total_num_scheduled_tokens != size or len(scheduled) != size
                or any(scheduled.get(req) != 1 for req in ids)
                or len(cached.req_ids) != size or any(
                    new and any(new) for new in cached.new_block_ids)
                or max(lengths) > MAX_LEN - 8 or min(lengths) < 1):
            return False
        delta = lengths[0] - base[0]
        window = self.bridge.window
        if delta <= 0 or any(n // window != start // window or n - start != delta
                             for n, start in zip(lengths, base)):
            return False
        states = self.runner.req_states
        for req, idx, n in zip(ids, mapping, lengths):
            if states.req_id_to_index.get(req) != idx or states.num_computed_tokens_np[idx] != n:
                return False
        if not self._verify(ids, lengths, batch, delta):
            return False
        row = self.row
        _, step = self._step(size)
        sampled = self.sampled[:size]
        emitted = step.emitted if self.saved is None else self.saved
        # No other reader can see this private state between these rows.
        # The final row supersedes every earlier GDN checkpoint.
        defer = self.saved is not None and row + 1 < self.masked_row
        self.deferred = (batch, md, lengths, row, delta) if defer else None
        self.bridge.advance(batch, md, lengths, row, delta, emitted=emitted,
                            sampled=sampled, staged=self.saved is not None, defer=defer)
        self.runner.postprocess_sampled(batch.idx_mapping, sampled, self.ones[:size],
                                        self.zeros[:size], batch.query_start_loc)
        self.ready = VerifiedOutput(ids, [[self.tokens[4*b + row]] for b in range(size)])
        self._advance(ids, lengths)
        if self.inflight is None and self.next_batch and self.row == self.count:
            _, following = self.next_batch
            if all(n % 128 and n <= MAX_LEN - 8 and n + 1 < self.ends[req]
                   for req, n in zip(ids, following)):
                self._start(*self._step(size))
                self.inflight = self.next_batch
        return True

    def decode(self, batch, md):
        size = batch.num_reqs
        if (size not in (1, 2) or batch.has_prefill or batch.num_tokens != size
                or not self.eligible.issuperset(batch.req_ids)
                or self.runner.masked_token_ids is not None):
            return None
        lengths = batch.num_computed_tokens_np.tolist()
        if min(lengths) < 1 or max(lengths) > MAX_LEN - 8:
            return None
        if self.bridge is None:
            self._bind()
        ids = tuple(batch.req_ids)
        kernel, step = self._step(size)
        if self.next_batch != (ids, lengths):
            self._leave()
            self.bridge.load(batch, md, lengths)
            self.draft.seed(batch, lengths)
            if size == 2:
                torch.npu.current_stream().synchronize()
                self.b1.peer.status()
            self.row = self.count = 0
        else:
            self.bridge.refresh(batch, md, lengths, self.row if self.row < self.count else 0)
        if not self._verify(ids, lengths, batch):
            return None
        # A fresh metadata descriptor already points to this token's slots.
        self.bridge.advance(batch, md, lengths, self.row, 0, staged=self.saved is not None)
        emitted = step.emitted if self.saved is None else self.saved
        sampled = emitted[:, self.row:self.row+1].to(torch.int64)
        self._advance(ids, lengths)
        self.context = batch, md, lengths, tuple(map(int, batch.idx_mapping_np))
        self.output = SamplerOutput(sampled, None, None, self.ones[:size], self.zeros[:size])
        return self.hidden[:size], []

    def sample(self, grammar):
        if grammar is not None:
            raise RuntimeError("Unexpected grammar on a greedy Mega request")
        result, self.output = self.output, None
        return result, result.num_sampled, result.num_rejected
