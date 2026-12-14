"""Private fixed-K owner, shared by the local fixture and integration prototype.

Source weights remain immutable. BF16 projection rounding precedes ranking.
The selected distribution deliberately differs from the original full head.
"""
from __future__ import annotations

import torch

PER_RANK_SHORTLIST = 2048


def greedy_local_pair(logits: torch.Tensor, vocab_ids: torch.Tensor | None = None):
    # Match current NPU greedy_argmax: ignore NaNs, then select first tie.
    scores = logits.float().masked_fill(logits.isnan(), -float("inf"))
    values, slots = scores.max(dim=-1)
    ids = slots if vocab_ids is None else vocab_ids[slots]
    return values, ids


class DraftShortlistOwner:
    """One stable scratch owner; publish once and consume twice per K2 cycle.

    Tensor operations are graph safe and do not read accepted counts on host.
    Generation admission is outside captured graphs. No head storage is replaced.
    """

    def __init__(self, source_weight: torch.Tensor, vocab_start: int = 0):
        if (source_weight.dtype != torch.bfloat16 or source_weight.ndim != 2
                or not source_weight.is_contiguous()
                or source_weight.shape[0] < PER_RANK_SHORTLIST):
            raise ValueError("shortlist requires contiguous unquantized BF16 rows")
        self.source_weight = source_weight
        self.vocab_start = vocab_start
        self.local_vocab, self.hidden = source_weight.shape
        self.signature = self._signature()
        device = source_weight.device
        self.seed_scores = torch.empty((1, self.local_vocab), dtype=torch.float32, device=device)
        self.top_scores = torch.empty((1, PER_RANK_SHORTLIST), dtype=torch.float32, device=device)
        self.top_ids = torch.empty((1, PER_RANK_SHORTLIST), dtype=torch.int64, device=device)
        self.local_ids = torch.empty_like(self.top_ids)
        self.sort_indices = torch.empty_like(self.top_ids)
        self.global_ids = torch.empty((PER_RANK_SHORTLIST,), dtype=torch.int64, device=device)
        self.packed_weight = torch.empty((PER_RANK_SHORTLIST, self.hidden), dtype=torch.bfloat16, device=device)
        self.generation = 0
        self.claimed_generation = 0
        self.batch_identity: int | None = None
        # Deterministic valid dummy rows before graph capture; not a real proposal.
        initial = torch.arange(PER_RANK_SHORTLIST, dtype=torch.int64, device=device)
        self.local_ids.copy_(initial.view(1, -1))
        self.global_ids.copy_(initial + vocab_start)
        self.packed_weight.copy_(source_weight[:PER_RANK_SHORTLIST])
        self.ready_event = None

    def _signature(self):
        weight = self.source_weight
        return (id(weight), weight.data_ptr(), tuple(weight.shape), tuple(weight.stride()), weight.dtype, weight.device)

    def assert_source_owner(self):
        if self._signature() != self.signature:
            raise RuntimeError("shortlist source head storage changed")

    def publish_tensors(self, target_logits: torch.Tensor, num_sampled: torch.Tensor,
                        cu_num_logits: torch.Tensor) -> None:
        """Enqueue selection/gather; target_logits may be full TP-gathered logits."""
        if (target_logits.ndim != 2 or target_logits.dtype != torch.float32
                or target_logits.shape[1] < self.vocab_start + self.local_vocab
                or num_sampled.numel() != 1 or cu_num_logits.numel() != 2):
            raise ValueError("shortlist producer requires one request and original FP32 logits")
        # num_sampled may be zero during a chunked prefill: dummy first row is
        # safe because that request's proposal is never committed. Real decode
        # has 1..3 accepted+bonus rows. No device value controls a Python branch.
        row = cu_num_logits[:1].to(torch.int64) + num_sampled[:1].to(torch.int64).clamp_min(1) - 1
        local = target_logits[:, self.vocab_start:self.vocab_start + self.local_vocab]
        torch.index_select(local, 0, row, out=self.seed_scores)
        self.seed_scores.masked_fill_(self.seed_scores.isnan(), -float("inf"))
        torch.topk(self.seed_scores, PER_RANK_SHORTLIST, dim=-1, largest=True,
                   sorted=False, out=(self.top_scores, self.top_ids))
        # Sort by real ID, so all finite/NaN/inf BF16 ties use smallest ID.
        torch.sort(self.top_ids, dim=-1, out=(self.local_ids, self.sort_indices))
        torch.index_select(self.source_weight, 0, self.local_ids.view(-1), out=self.packed_weight)
        torch.add(self.local_ids.view(-1), self.vocab_start, out=self.global_ids)

    def publish(self, target_logits, num_sampled, cu_num_logits, batch_identity: int):
        self.assert_source_owner()
        self.publish_tensors(target_logits, num_sampled, cu_num_logits)
        self.generation += 1
        self.batch_identity = batch_identity
        if self.source_weight.device.type == "npu":
            if self.ready_event is None:
                self.ready_event = torch.npu.Event()
            self.ready_event.record(torch.npu.current_stream(self.source_weight.device))

    def claim(self, batch_identity: int, *, dummy_run: bool = False):
        if dummy_run:
            return
        self.assert_source_owner()
        if self.batch_identity != batch_identity or self.generation <= self.claimed_generation:
            raise RuntimeError("missing or stale shortlist generation")
        if self.ready_event is not None:
            torch.npu.current_stream(self.source_weight.device).wait_event(self.ready_event)
        self.claimed_generation = self.generation

    def local_projection(self, hidden: torch.Tensor):
        return torch.nn.functional.linear(hidden, self.packed_weight)


class PackedDraftHead:
    """Read-only projection view; never mutate/register a replacement Parameter."""

    def __init__(self, original_head, weight):
        from types import SimpleNamespace

        self.original_head = original_head
        self.weight = weight
        self.tp_size = original_head.tp_size
        # Packed rows have no padding; explicit global IDs supply the mapping.
        self.shard_indices = SimpleNamespace(num_org_vocab_padding=0, org_vocab_start_index=0)

    def __getattr__(self, name):
        return getattr(self.original_head, name)


class DraftShortlistLifecycle:
    """Safe load-time producer graphs + explicit one-generation K2 lease.

    Producer staging/events are integration overhead not measured by r117's
    direct complete-chain local graph. This remains a private CPU prototype.
    """

    def __init__(self, original_head, vocab_size):
        self.original_head = original_head
        self.owner = DraftShortlistOwner(original_head.weight, original_head.shard_indices.org_vocab_start_index)
        self.packed_head = PackedDraftHead(original_head, self.owner.packed_weight)
        self.vocab_size = vocab_size
        self.producer_graph = None
        self.generation = 0
        self.claimed_generation = 0
        self.batch_identity = None
        self.has_consumed = False
        device = original_head.weight.device
        self.producer_logits = torch.zeros((3, vocab_size), dtype=torch.float32, device=device)
        self.producer_num_sampled = torch.ones((1,), dtype=torch.int32, device=device)
        self.producer_cu = torch.zeros((2,), dtype=torch.int32, device=device)
        self.producer_ready = torch.npu.Event()
        self.consumer_done = torch.npu.Event()

    def prepare_producer_graphs(self):
        """Called exactly once after shared-head binding, before model captures."""
        if self.producer_graph is not None or torch.npu.is_current_stream_capturing():
            raise RuntimeError("producer preparation requires a fresh safe startup stage")
        # The graph always owns three staging rows. Short prefill/final-tail
        # inputs copy their live prefix, and device cu/num_sampled select only
        # that prefix. Thus a real M2 target tail needs no new graph or route.
        self.producer_cu[1:].fill_(3)
        self.owner.publish_tensors(self.producer_logits, self.producer_num_sampled, self.producer_cu)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, auto_dispatch_capture=True):
            self.owner.publish_tensors(self.producer_logits, self.producer_num_sampled, self.producer_cu)
        self.producer_graph = graph

    def _assert_shared_owner(self):
        if self.original_head.weight is not self.owner.source_weight:
            raise RuntimeError("shortlist's shared head Parameter was replaced")
        self.owner.assert_source_owner()

    def publish_from_sampler(self, logits, input_batch, num_sampled, sampling_states, grammar_output):
        self._assert_shared_owner()
        if self.generation != self.claimed_generation:
            raise RuntimeError("cannot replace an unclaimed shortlist generation")
        if (input_batch.num_reqs != 1 or logits.shape[0] not in (1, 2, 3)
                or self.producer_graph is None
                or logits.shape[1] != self.vocab_size
                or grammar_output is not None or input_batch.has_structured_output_reqs):
            raise ValueError("shortlist requires one ordinary request with one to three target logits")
        # This is the sampler's existing CPU mirror; no device read or sync.
        if bool((sampling_states.temperature.np[input_batch.idx_mapping_np] != 0).any()):
            raise ValueError("dynamic draft shortlist is qualified for greedy target only")
        stream = torch.npu.current_stream(self.owner.source_weight.device)
        if self.has_consumed:
            stream.wait_event(self.consumer_done)
        self.producer_logits[:logits.shape[0]].copy_(logits)
        self.producer_num_sampled.copy_(num_sampled)
        self.producer_cu.copy_(input_batch.cu_num_logits)
        self.producer_graph.replay()
        self.producer_ready.record(stream)
        self.generation += 1
        self.batch_identity = id(input_batch)

    def begin_proposal(self, input_batch, *, dummy_run):
        if dummy_run:
            return
        self._assert_shared_owner()
        if self.batch_identity != id(input_batch) or self.generation <= self.claimed_generation:
            raise RuntimeError("proposal did not receive a fresh sampler-owned shortlist")
        torch.npu.current_stream(self.owner.source_weight.device).wait_event(self.producer_ready)
        self.claimed_generation = self.generation

    def end_proposal(self, *, dummy_run):
        if not dummy_run:
            self.consumer_done.record(torch.npu.current_stream(self.owner.source_weight.device))
            self.has_consumed = True


def bind_draft_shortlist(vllm_config, target_model, draft_model):
    """Bind the very same head selected by the upstream draft loader."""
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
    import torch_npu

    parallel = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    if spec is None:
        raise ValueError("dynamic draft shortlist requires speculative_config")
    head = draft_model.lm_head
    processor = draft_model.logits_processor
    # ConditionalGeneration stores the shared head on its language model.
    # Reuse the loader's resolution exactly; a top-level-only identity check
    # incorrectly rejects that original shared owner.
    target_language_model = (target_model.get_language_model()
                             if hasattr(target_model, "get_language_model")
                             else target_model)
    target_head = get_target_lm_head(target_model, target_language_model)
    predicates = {
        "K2": spec.num_speculative_tokens == 2,
        "greedy_draft": spec.draft_sample_method == "greedy",
        "standard_rejection": spec.rejection_sample_method == "standard",
        "local_argmax": spec.use_local_argmax_reduction,
        "no_adaptive_verification": not spec.enable_adaptive_verification,
        "no_head_quantization": spec.draft_lm_head_quantization is None,
        "TP2": parallel.tensor_parallel_size == 2,
        "DP1_PP1": parallel.data_parallel_size == parallel.pipeline_parallel_size == 1,
        "PCP1_DCP1": parallel.prefill_context_parallel_size == parallel.decode_context_parallel_size == 1,
        "no_EP_ubatching": not parallel.enable_expert_parallel and not parallel.use_ubatching,
        "no_batch_sharded_sampling": not parallel.enable_batch_sharded_sampling,
        "batch1": vllm_config.scheduler_config.max_num_seqs == 1,
        "no_LoRA_watermark": vllm_config.lora_config is None and vllm_config.watermark_config is None,
        "no_logits_processors": not vllm_config.model_config.logits_processors,
        "qualified_model": type(draft_model).__name__ == "AscendQwen4ExpMTP",
        "original_shared_head_owner": target_head is head,
        "standard_head_TP2": head.parallel_mode.name == "STANDARD" and head.tp_size == 2,
        "NPU_BF16": head.weight.device.type == "npu" and head.weight.dtype == torch.bfloat16,
        "head_shape": tuple(head.weight.shape) == (124160, 2048),
        "head_stride": tuple(head.weight.stride()) == (2048, 1),
        "ND_head": torch_npu.get_npu_format(head.weight) in (0, 2),
        "unquantized_head": type(head.quant_method) is UnquantizedEmbeddingMethod,
        "no_bias": getattr(head, "bias", None) is None,
        "qualified_vocabulary": processor.org_vocab_size == 248320,
        "BF16_head_projection": processor.head_dtype in (None, torch.bfloat16),
        "original_logit_scaling": processor.scale == 1.0 and processor.soft_cap is None,
    }
    failed = [name for name, passed in predicates.items() if not passed]
    if failed:
        raise ValueError("dynamic draft shortlist qualification failed: " + ", ".join(failed))
    lifecycle = DraftShortlistLifecycle(head, processor.org_vocab_size)
    lifecycle.prepare_producer_graphs()
    draft_model.draft_vocab_shortlist = lifecycle
    return lifecycle
