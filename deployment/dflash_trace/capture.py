"""Eager-only worker capture at already-materialized HC boundaries.

Loaded only by the opt-in offline collector. No changes to serving model code.
"""
from functools import wraps
from pathlib import Path

import torch
from safetensors.torch import save_file


class HCCapture:
    def __init__(self, model, layer_ids, output_dir):
        language = getattr(model, 'language_model', model)
        self.backbone = language.model
        self.config = self.backbone.config
        self.layers = tuple(layer_ids)
        if (self.config.hc_count, self.config.hidden_size) != (4, 2048):
            raise ValueError('Collector requires Qwen4 HC=4, hidden_size=2048')
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError('Selected block IDs must be nonempty and unique')
        if any(i < 0 or i >= len(self.backbone.layers) for i in self.layers):
            raise ValueError('Selected block ID outside target backbone')
        from vllm.distributed import get_tp_group
        self.rank = get_tp_group().rank_in_group
        self.output_dir = Path(output_dir)
        self.active = None
        self.features = {}
        self.restores = []
        self.offset = 0
        self.chunks = []
        self.failure = None
        self.boundary_checks = []
        self.boundary_routes = []
        # A block output is first materialized by the NEXT block's attention
        # HC, before that next block's PLE addition/mixing. The final block is
        # materialized by the model's final mixer.
        for block in self.layers:
            owner = (self.backbone.hyper_connection_mixer
                     if block == len(self.backbone.layers)-1
                     else self.backbone.layers[block+1].attn_hyper_connection)
            self._wrap(owner, 'combine', block, returns_tuple=False)
            self._wrap(owner, 'combine_and_mix', block, returns_tuple=True)
            final = block == len(self.backbone.layers)-1
            self.boundary_routes.append({
                'block_id':block, 'final_mixer':final,
                'next_has_ple':False if final else self.backbone.layers[block+1].ple is not None,
                'owner':'final_hc_mixer' if final else f'layers.{block+1}.attn_hyper_connection',
            })
        # support_torch_compile.__call__ invokes self.forward directly in eager
        # mode, bypassing nn.Module forward hooks. Wrap this instance's forward
        # instead, and restore it exactly when collection ends.
        self._wrap_forward()
        self.language = language

    def _wrap_forward(self):
        module = self.backbone
        original = module.forward
        had_instance = 'forward' in module.__dict__
        previous = module.__dict__.get('forward')
        @wraps(original)
        def forward(*args, **kwargs):
            self._before(module, args, kwargs)
            output = original(*args, **kwargs)
            self._after(module, args, kwargs, output)
            return output
        module.forward = forward
        self.restores.append((module, 'forward', had_instance, previous))

    @staticmethod
    def _combine_reference(args, kwargs):
        names = ('hidden_states', 'prev_block_output', 'prev_injection')
        values = [args[i] if i < len(args) else kwargs.get(name)
                  for i, name in enumerate(names)]
        # combine and combine_and_mix use different public parameter names.
        if values[1] is None:
            values[1] = kwargs.get('block_output')
        if values[2] is None:
            values[2] = kwargs.get('injection')
        residual, block, injection = values
        if residual is None or block is None or residual.shape[0] == 0:
            raise RuntimeError('Missing HC inputs for independent boundary check')
        rows = sorted({0, residual.shape[0]-1})
        residual = residual.detach()[rows].cpu().reshape(len(rows), 4, 2048).float()
        # Sequence-parallel padding may have residual rows with no block row.
        block_rows = [min(row, block.shape[0]-1) for row in rows]
        update = (block.detach()[block_rows].cpu().float().unsqueeze(1)
                  if block.shape[0] else torch.zeros((len(rows), 1, 2048)))
        for i, row in enumerate(rows):
            if row >= block.shape[0]:
                update[i].zero_()
        if injection is not None:
            update = update * injection.detach()[rows].cpu().float().unsqueeze(-1)
        return rows, (residual + update).to(torch.bfloat16).flatten(1)

    def _wrap(self, module, name, block, returns_tuple):
        original = getattr(module, name)
        had_instance = name in module.__dict__
        previous = module.__dict__.get(name)
        @wraps(original)
        def wrapped(*args, **kwargs):
            reference = (self._combine_reference(args, kwargs)
                         if self.active is not None and block not in self.features else None)
            result = original(*args, **kwargs)
            if self.active is not None and block not in self.features:
                value = result[0] if returns_tuple else result
                rows, expected = reference
                actual = value.detach()[rows].cpu()
                error = (actual.float()-expected.float()).abs().max().item()
                if not torch.equal(actual, expected):
                    raise RuntimeError(f'HC block {block} differs from independent CPU combine: {error}')
                self.boundary_checks.append({
                    'block_id':block, 'chunk_start':self.offset, 'rank':self.rank,
                    'method':name, 'local_rows_checked':rows, 'max_abs_error':error,
                })
                if getattr(self.backbone, 'use_hc_sequence_parallel', False):
                    from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather
                    value = sp_all_gather(value)[:self.current_rows]
                if self.rank == 0:
                    # Clone before later in-place buffer reuse. CPU transfer is
                    # deferred until the eager backbone forward has finished.
                    self.features[block] = value.detach().clone()
                else:
                    self.features[block] = True
            return result
        setattr(module, name, wrapped)
        self.restores.append((module, name, had_instance, previous))

    def _before(self, module, args, kwargs):
        if self.active is None:
            return
        if torch.compiler.is_compiling() or torch.npu.is_current_stream_capturing():
            raise RuntimeError('HC trace collector requires eager execution')
        positions = kwargs.get('positions', args[1] if len(args) > 1 else None)
        if positions is None:
            raise RuntimeError('Missing model positions during trace replay')
        self.positions = positions.detach().clone()
        self.current_rows = positions.shape[-1]
        self.features = {}

    def _after(self, module, args, kwargs, output):
        if self.active is None:
            return
        if not isinstance(output, torch.Tensor) or output.shape != (self.current_rows, 2048):
            raise RuntimeError('Unexpected final teacher LM-head input shape')
        # LogitsProcessor gathers TP shards: EVERY rank must enter this call.
        check_rows = sorted({0, output.shape[0]-1})
        with torch.no_grad():
            logits = self.language.compute_logits(output.detach()[check_rows])
            if logits is not None:
                top_values, top_ids = logits.float().max(dim=-1)
        if self.rank != 0:
            self.offset += self.current_rows
            return
        missing = set(self.layers)-set(self.features)
        if missing:
            raise RuntimeError(f'HC boundaries not observed: {sorted(missing)}')
        positions = self.positions.to('cpu', dtype=torch.int64).contiguous()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)
        rows = output.shape[0]
        expected = torch.arange(self.offset, self.offset+rows, dtype=torch.int64)
        if not all(torch.equal(axis, expected) for axis in positions):
            raise RuntimeError('Replay positions padded, repeated, reordered, or non-text; refusing trace')
        if self.offset+rows > len(self.active['token_ids']):
            raise RuntimeError('Unexpected generation/draft rows in teacher replay')
        raw = torch.stack([self.features[i] for i in self.layers], dim=1)
        if raw.shape != (rows, len(self.layers), 8192):
            raise RuntimeError(f'Unexpected HC tensor shape: {tuple(raw.shape)}')
        head = output.detach()
        # Tiny, same-forward head reference for the exported head-input check.
        # Keep the reference top-1/value, not full vocabulary logits on disk.
        start, end = self.offset, self.offset+rows
        record = self.active
        tensors = {
            'token_ids': torch.tensor(record['token_ids'][start:end], dtype=torch.int32),
            'target_hc': raw.reshape(rows, len(self.layers), 4, 2048).to('cpu').contiguous(),
            'teacher_head_input': head.to('cpu').contiguous(),
            'position_ids': positions,
            'loss_mask': torch.tensor(record['loss_mask'][start:end], dtype=torch.uint8),
            'reasoning_mask': torch.tensor(record['reasoning_mask'][start:end], dtype=torch.uint8),
            'attention_mask': torch.ones(rows, dtype=torch.uint8),
            'document_ids': torch.zeros(rows, dtype=torch.int32),
            'head_check_rows': torch.tensor(check_rows, dtype=torch.int64),
            'head_check_top_ids': top_ids.to('cpu').contiguous(),
            'head_check_top_values': top_values.to('cpu').contiguous(),
        }
        for key in ('target_hc', 'teacher_head_input'):
            if tensors[key].dtype != torch.bfloat16 or not torch.isfinite(tensors[key]).all():
                raise RuntimeError(f'Invalid BF16/finite contract for {key}')
        sample_dir = self.output_dir / record['storage_id']
        sample_dir.mkdir(parents=True, exist_ok=True)
        name = f'chunk-{len(self.chunks):06d}.safetensors'
        destination = sample_dir/name
        temporary = destination.with_suffix('.safetensors.partial')
        save_file(tensors, str(temporary), metadata={'schema':'qwen4-dflash-hc-v1', 'token_start':str(start), 'token_end':str(end)})
        temporary.replace(destination)
        self.chunks.append({'file':str(destination.relative_to(self.output_dir)), 'start':start, 'end':end, 'position_axes':positions.shape[0]})
        self.offset = end
        self.features = {}

    def begin(self, record):
        if self.active is not None:
            raise RuntimeError('A trace sample is already active')
        if self.rank == 0:
            sample_dir = self.output_dir/record['storage_id']
            if sample_dir.exists() and any(sample_dir.iterdir()):
                raise FileExistsError(f'Refusing existing sample payload: {sample_dir}')
        self.active = record
        self.offset = 0
        self.chunks = []
        self.boundary_checks = []

    def finish(self):
        try:
            if self.active is None or self.offset != len(self.active['token_ids']):
                raise RuntimeError(f'Incomplete replay: {self.offset} captured rows')
            return {'rank':self.rank, 'rows':self.offset, 'chunks':self.chunks,
                    'hc_boundary_checks':self.boundary_checks}
        finally:
            self.active = None
            self.features = {}

    def close(self):
        self.active = None
        for module, name, had_instance, previous in reversed(self.restores):
            if had_instance:
                setattr(module, name, previous)
            else:
                delattr(module, name)


def install(worker, layer_ids, output_dir):
    if getattr(worker, '_qwen4_hc_capture', None) is not None:
        raise RuntimeError('Capture already installed')
    runner = worker.model_runner
    if runner.vllm_config.speculative_config is not None:
        raise ValueError('Teacher replay must disable speculative decoding')
    if not runner.vllm_config.model_config.enforce_eager:
        raise ValueError('Teacher replay must enforce eager mode')
    worker._qwen4_hc_capture = HCCapture(runner.model, layer_ids, output_dir)
    return {'rank':worker._qwen4_hc_capture.rank, 'enabled':True,
            'boundary_routes':worker._qwen4_hc_capture.boundary_routes,
            'forward_interception':'temporary_instance_forward_wrapper'}


def begin(worker, record):
    worker._qwen4_hc_capture.begin(record)


def finish(worker):
    return worker._qwen4_hc_capture.finish()


def close(worker):
    capture = getattr(worker, '_qwen4_hc_capture', None)
    if capture is not None:
        capture.close()
        del worker._qwen4_hc_capture


def verify_head(worker, chunks):
    """Reload disk head features; all TP ranks recompute exact teacher top-1."""
    from safetensors.torch import load_file
    capture = worker._qwen4_hc_capture
    device = capture.language.lm_head.weight.device
    max_error = 0.0
    checked = 0
    with torch.inference_mode():
        for chunk in chunks:
            data = load_file(str(capture.output_dir/chunk['file']))
            head = data['teacher_head_input'][data['head_check_rows']].to(device)
            logits = capture.language.compute_logits(head)
            if logits is not None:
                values, ids = logits.float().max(dim=-1)
                ids, values = ids.cpu(), values.cpu()
                if not torch.equal(ids, data['head_check_top_ids']):
                    raise RuntimeError('Exported head input changes teacher top-1')
                error = (values-data['head_check_top_values']).abs().max().item()
                if error != 0:
                    raise RuntimeError(f'Exported head input changes teacher logit: {error}')
                max_error = max(max_error,error)
            checked += len(data['head_check_rows'])
    return {'rank':capture.rank, 'rows_checked':checked, 'max_abs_logit_error':max_error}
