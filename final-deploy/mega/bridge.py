"""Move one-token vLLM decode state into and out of a four-row verification."""
import re

import torch

from .transfer import Commit


def _window(cache, rows, channels):
    """Canonicalize the two Mamba convolution layouts without copying the pool."""
    if cache.shape[1:] == (channels, rows):
        cache = cache.transpose(1, 2)
    if cache.shape[1:] != (rows, channels):
        raise ValueError(f"Unexpected non-spec convolution shape {cache.shape}")
    return cache


def _load_ring(window, ring, end):
    """Restore the chronological window ending just before end."""
    n = len(window)
    if end < n:
        ring.zero_()
        if end:
            ring[:end].copy_(window[-end:])
        return
    start = (end - n) % len(ring)
    cut = min(n, len(ring) - start)
    ring[start:start + cut].copy_(window[:cut])
    if cut < n:
        ring[:n - cut].copy_(window[cut:])


class Bridge:
    """The scheduler owns the physical pages and advances one token per commit."""

    def __init__(self, runner, b1_state, b2_state, draft_ring, staging):
        self.runner = runner
        self.states = (b1_state, b2_state)
        ctx = runner.compilation_config.static_forward_context

        def layers(suffix):
            indexed = [(int(match[1]), name) for name in ctx
                       if name.endswith(suffix) and (match := re.search(r"(?:^|\.)layers\.(\d+)\.", name))]
            return [name for _, name in sorted(indexed)]

        self.main = layers(".self_attn.attn")
        self.raw = [name.removesuffix(".attn") + ".indexer.raw_key_cache" for name in self.main]
        self.compressed = [name.removesuffix(".attn") + ".indexer.compressed_key_cache" for name in self.main]
        self.gdn = layers(".linear_attn")
        self.ple, = layers(".ple")
        if len(self.main) != 10 or len(self.gdn) != 30:
            raise ValueError("Expected ten QSA and thirty GDN layers")

        self._pages = []
        self._index = []
        for name, raw, compressed in zip(self.main, self.raw, self.compressed):
            k, v = ctx[name].kv_cache
            block = k.size(1)
            if (k.dtype != torch.bfloat16 or v.dtype != k.dtype or v.shape != k.shape
                    or k.shape[2:] != (1, 256) or block % 128 or k.stride() != v.stride()
                    or k.stride(1) != 256 or k.stride(3) != 1):
                raise ValueError(f"Invalid QSA page layout for {name}")
            width = (runner.max_model_len + block - 1) // block
            table = torch.empty((2, width), device=k.device, dtype=torch.int32)
            self._pages.append((k, v, table, width, block, k.stride(0)))
            owner = ctx[raw]
            self._index.append((owner.key_cache, owner.rope_position_cache, ctx[compressed].kv_cache))

        self._recurrent = []
        for name in self.gdn:
            conv, ssm = ctx[name].kv_cache
            if ssm.shape[1:] != (16, 128, 128) or ssm.dtype != torch.bfloat16:
                raise ValueError(f"Invalid BF16 GDN state for {name}")
            self._recurrent.append((_window(conv, 3, 4096), ssm))
        self._ple = _window(ctx[self.ple].kv_cache[0], 9, 8192)
        # A scheduler block spans an integral number of contiguous kernel
        # pages. Main K/V and compressed keys share the same manager table.
        self.window = self.window_size()
        self._loaded = None
        self.transfer = Commit(self, draft_ring, staging=staging)

    def window_size(self):
        owners = set(self.main + self.compressed)
        for group in self.runner.kv_cache_config.kv_cache_groups:
            if owners.issubset(group.layer_names):
                span = group.block_size
                if span % 128 == 0 and all(p[4] == 128 for p in self._pages):
                    return span
        return 128

    def pages(self):
        return self._pages

    def _slots(self, md, lengths):
        # GDN layers can belong to different scheduler groups. Coalesce duplicate
        # metadata and transfer all live row numbers with a single host wait.
        batch_size = len(lengths)
        columns, offsets, fields = {}, {}, []
        for names, field in ((self.gdn, "non_spec_state_indices_tensor"),
                             ([self.ple], "state_indices_tensor"),
                             (self.raw, "slot_mapping")):
            for name in names:
                value = getattr(md[name], field)
                key = id(value)
                if key not in offsets:
                    offsets[key] = len(fields)
                    fields.append(value[:batch_size].reshape(batch_size, -1)[:, 0].int())
                columns[name] = offsets[key]
        rows = torch.stack(fields).cpu().tolist()
        slots = {name: rows[i] for name, i in columns.items()}
        for name in self.gdn + [self.ple] + self.raw:
            if min(slots[name]) <= 0:
                raise ValueError(f"Missing live state for {name}")
        return slots

    def _ngram(self, state, batch, b, end):
        # vLLM records the sampled successor itself in postprocess_sampled.
        # Its history already contains this step's anchor, never a speculative suffix.
        dst = state.ngram.view(-1, 2)[b]
        if end < 2:
            dst.fill_(self.runner.model_state.ngram_eos_token_id)
        if end:
            tokens = self.runner.req_states.all_token_ids.gpu[int(batch.idx_mapping_np[b])]
            dst[2 - min(2, end):].copy_(tokens[max(0, end - 2):end])

    def _import(self, batch, md, lengths, slots):
        size = len(batch.req_ids)
        state = self.states[size - 1]
        for b, length in enumerate(lengths):
            self._ngram(state, batch, b, length)
            ple = state.ple if size == 1 else state.ple[b]
            _load_ring(self._ple[slots[self.ple][b]], ple, length)
            for i, (conv, ssm) in enumerate(self._recurrent):
                slot = slots[self.gdn[i]][b]
                history = state.conv[i] if size == 1 else state.conv[i, b]
                snapshots = state.checkpoints[i] if size == 1 else state.gdn[i, b]
                _load_ring(conv[slot], history, length)
                if length:
                    snapshots[0].copy_(ssm[slot])
                else:
                    snapshots[0].zero_()

            tails = {}
            for i, (raw, _, compressed) in enumerate(self._index):
                pending = state.raw[i] if size == 1 else state.raw[i, b]
                index = state.index[i] if size == 1 else state.qsa[i, b]
                raw_page = slots[self.raw[i]][b] // raw.size(1)
                # Both raw rings hold whole four-token groups. Only the
                # unfinished group is visible at the start of verification.
                tail = length % 4
                if tail:
                    start = length - tail
                    src = start % raw.size(1)
                    dst = start % 8
                    pending[dst:dst + tail].copy_(raw[raw_page, src:src + tail, 0])

                # Compressed kernel pages have their own table and page width.
                # Gather full pages straight into the persistent scan buffer.
                pages = md[self.compressed[i]].block_table
                ids = pages[b]
                span = compressed.size(1)
                full, tail = divmod(length // 4, span)
                if full:
                    dst = index[:full * span].view(full, span, 1, 128)
                    torch.index_select(compressed, 0, ids[:full], out=dst)
                if tail:
                    # The final page may contain stale keys beyond the visible prefix.
                    key = id(pages), span
                    if key not in tails:
                        rows = torch.arange(tail, dtype=ids.dtype, device=ids.device)
                        tails[key] = ids[full:full + 1] * span + rows
                    torch.index_select(compressed.view(-1, 128), 0, tails[key],
                                       out=index[full * span:length // 4])

    def refresh(self, batch, md, lengths, row=0):
        """Rebind live pages for a continuing round without touching kernel state."""
        size = len(batch.req_ids)
        if size not in (1, 2) or len(lengths) != size:
            raise ValueError("Expected one or two live decode requests")
        for name, (_, _, table, width, block, _) in zip(self.main, self._pages):
            live = min(width, (max(lengths) // self.window + 1) * self.window // block)
            src = md[name].block_table
            if live > min(width, src.size(1)):
                raise ValueError(f"Insufficient QSA block table for {name}")
            table[:size, :live].copy_(src[:size, :live])
        self._loaded = tuple(batch.req_ids), tuple(n - row for n in lengths)

    def load(self, batch, md, lengths):
        self.refresh(batch, md, lengths)
        size = len(batch.req_ids)
        state = self.states[size - 1]
        (state.step.accepted if size == 1 else state.slots).zero_()
        target = state.step.lengths if size == 1 else state.lengths
        for b, length in enumerate(lengths):
            target[b].fill_(length)
        slots = self._slots(md, lengths)
        self._import(batch, md, lengths, slots)

    def commit(self, batch, md, lengths, row, *, emitted=None, sampled=None):
        self.advance(batch, md, lengths, row, 0, emitted=emitted, sampled=sampled)

    def advance(self, batch, md, lengths, row, delta, *, emitted=None, sampled=None, staged=False, defer=False):
        """Reuse metadata only while the request order, pages and state slots remain fixed."""
        requests, prior = self._loaded
        if tuple(batch.req_ids) != requests or len(lengths) != len(prior):
            raise ValueError("Verification batch no longer matches this decode step")
        if delta and isinstance(row, int) and row == 0:
            # A continuing decode can start a new verification on the same pages.
            prior = tuple(lengths)
            self._loaded = requests, prior
        if not isinstance(row, torch.Tensor) and (
                row not in range(4) or any(n != start + row for n, start in zip(lengths, prior))):
            raise ValueError("Verification row no longer matches this decode step")
        if delta < 0 or any(delta > n % self.window for n in lengths):
            raise ValueError("Cannot reuse attention metadata across an allocation boundary")
        self.transfer(batch, md, lengths, row, delta, emitted, sampled, staged=staged, defer=defer)

    def check(self):
        self.transfer.check()
