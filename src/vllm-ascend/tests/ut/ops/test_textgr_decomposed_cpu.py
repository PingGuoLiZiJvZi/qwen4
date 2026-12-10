# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Verify the decomposed TextGR contract without importing vLLM on the host."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize(
    ("rows", "enabled", "expected"), [(79, True, "plain"), (80, True, "segmented"), (112, False, "stock")]
)
@pytest.mark.parametrize("use_combine", [False, True])
def test_model_textgr_combines_final_weights_and_selects_norm(rows, enabled, expected, use_combine):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    node = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.ClassDef) and node.name == "AscendTextGatedResidual"
    )
    residual = torch.ones((rows, 128), dtype=torch.bfloat16)
    block = torch.ones((rows, 32), dtype=torch.bfloat16)
    weights = torch.full((rows, 4), 1.5, dtype=torch.bfloat16)
    normalized = torch.ones_like(residual)
    combined = torch.full_like(residual, 2.5)
    stock = (combined, block, weights if use_combine else None)
    projected = (combined, block, weights if use_combine else None)
    selectors = {
        "_hc_combine_final_norm": Mock(return_value=(combined, normalized)),
        "_hc_combine_final_norm_segmented": Mock(return_value=(combined, normalized)),
    }
    scope = {"GatedResidual": object, "torch": torch, **selectors}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    cls = scope[node.name]
    module = SimpleNamespace(
        _textgr_enabled=True,
        _textgr_gamma=normalized[0],
        _can_mix_textgr_nz=Mock(return_value=enabled),
        config=SimpleNamespace(rms_norm_eps=1e-6, hc_lowrank=16),
        hc_count=4,
        use_combine=use_combine,
        combine=Mock(return_value=combined),
        mix=Mock(return_value=stock),
        mix_textgr_decomposed=Mock(return_value=projected),
    )
    result = cls.combine_and_mix(module, residual, block, weights)
    if expected == "stock":
        module.combine.assert_called_once_with(residual, block, weights)
        module.mix.assert_called_once_with(combined)
        module.mix_textgr_decomposed.assert_not_called()
        assert result is stock
    else:
        selector = selectors["_hc_combine_final_norm" if expected == "plain" else "_hc_combine_final_norm_segmented"]
        selector.assert_called_once()
        assert selector.call_args.args[2] is weights
        module.mix_textgr_decomposed.assert_called_once_with(
            combined, use_nz=True, normalized=normalized, fuse_down_activation=True
        )
        module.combine.assert_not_called()
        assert result is projected


@pytest.mark.parametrize("rows,width,channels,rank", [(1, 11, 3, 7), (8, 32, 4, 16), (19, 73, 2, 33)])
@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("fuse_down_activation", [False, True])
def test_textgr_decomposition_preserves_bf16_boundaries(rows, width, channels, rank, with_gate, fuse_down_activation):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    node = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_textgr_decomposed_mix"
    )

    def hc_silu(x, count):
        return F.silu(x.float() / count).to(x.dtype)

    def hc_gate_mix(x, gate, count):
        return (x.float() * gate.float().sigmoid()).reshape(rows, count, width).mean(1).to(x.dtype)

    scope = {"torch": torch, "F": F, "hc_silu": hc_silu, "hc_gate_mix": hc_gate_mix}
    hc_source = path.parents[2] / "ops/triton/qwen4_exp/hc.py"
    helper = next(
        example
        for example in ast.parse(hc_source.read_text(encoding="utf-8")).body
        if isinstance(example, ast.FunctionDef) and example.name == "_hc_down_silu_inject"
    )
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(hc_source), "exec"), scope)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    rng = torch.Generator().manual_seed(319)
    hidden = width * channels
    normalized = torch.randn((rows, hidden), generator=rng, dtype=torch.bfloat16) * 0.2
    # Keep the disposable fused down/gate padding poisoned to detect accidental use.
    down = torch.randn((rank + (channels + 3 if with_gate else 0), hidden), generator=rng, dtype=torch.bfloat16)
    down *= 0.1
    if with_gate:
        down[rank + channels :] = torch.nan
    up = torch.randn((hidden, rank), generator=rng, dtype=torch.bfloat16) * 0.1
    mixed, injection = scope[node.name](
        normalized, down, up, rank, channels, with_gate, fuse_down_activation=fuse_down_activation
    )
    rank_ref = F.linear(normalized.double(), down[:rank].double()).to(normalized.dtype)
    divided = rank_ref.double() / channels
    activated_ref = (divided * divided.sigmoid()).to(normalized.dtype)
    gate_ref = F.linear(activated_ref.double(), up.double()).to(normalized.dtype).double().sigmoid()
    mixed_ref = (normalized.double() * gate_ref).reshape(rows, channels, width).mean(1).to(normalized.dtype)
    torch.testing.assert_close(mixed, mixed_ref, atol=1e-4, rtol=8e-3)
    if with_gate:
        logits_ref = F.linear(normalized.double(), down[rank : rank + channels].double()).to(normalized.dtype)
        injection_ref = (2 * (logits_ref.double() / channels).sigmoid()).to(normalized.dtype)
        torch.testing.assert_close(injection, injection_ref, atol=0, rtol=0)
    else:
        assert injection is None


@pytest.mark.parametrize(
    ("capturing", "rows", "expected"),
    [
        (False, 64, False),
        (True, 64, True),
        (True, 256, True),
        (True, 257, False),
        (True, 4096, False),
        (True, 0, False),
    ],
)
def test_textgr_nz_gating_respects_graph_scope_and_max_rows(capturing, rows, expected):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    parsed = ast.parse(path.read_text(encoding="utf-8")).body
    max_rows_assign = next(
        n
        for n in parsed
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_HC_DECOMPOSED_MAX_ROWS" for t in n.targets)
    )
    scope_fn = next(n for n in parsed if isinstance(n, ast.FunctionDef) and n.name == "_hc_decomposed_scope_active")
    cls_node = next(n for n in parsed if isinstance(n, ast.ClassDef) and n.name == "AscendTextGatedResidual")
    scope = {
        "GatedResidual": object,
        "torch": torch,
        "_in_aclgraph_capture_or_warmup": lambda: capturing,
    }
    exec(compile(ast.Module(body=[max_rows_assign], type_ignores=[]), str(path), "exec"), scope)
    exec(compile(ast.Module(body=[scope_fn, cls_node], type_ignores=[]), str(path), "exec"), scope)
    cls = scope["AscendTextGatedResidual"]
    gamma = torch.ones((128,), dtype=torch.float32)
    module = SimpleNamespace(
        _textgr_gamma=gamma,
        _textgr_nz_down=torch.ones((16, 128), dtype=torch.bfloat16),
        _textgr_nz_up=torch.ones((128, 16), dtype=torch.bfloat16),
        hyper_hidden_size=128,
    )
    hidden = torch.ones((rows, 128), dtype=torch.bfloat16)
    assert cls._can_mix_textgr_nz(module, hidden) is expected


@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize("use_combine", [False, True])
def test_textgr_runtime_dispatch_keeps_prefill_native(rows, use_combine):
    """Choose by actual rows inside the op, independent of the tracing shape."""
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "_textgr_mix_runtime")
    x = torch.zeros((rows, 8192), dtype=torch.bfloat16)
    mixed = torch.ones((rows, 2048), dtype=torch.bfloat16)
    injection = torch.ones((rows, 4), dtype=torch.bfloat16) if use_combine else None
    native = Mock(return_value=(mixed.unsqueeze(0), injection.unsqueeze(0) if injection is not None else None))
    normalized = Mock(return_value=x)
    decomposed = Mock(return_value=(mixed, injection))
    fake_torch = SimpleNamespace(
        Tensor=torch.Tensor,
        ops=SimpleNamespace(cann_ops_transformer=SimpleNamespace(text_gated_residual=native)),
    )
    scope = {"torch": fake_torch, "_grouped_gemma_rmsnorm": normalized, "_textgr_decomposed_mix": decomposed}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    down, up = torch.zeros((272, 8192)), torch.zeros((8192, 256))
    result = scope[node.name](x, x[0], down, up, down, up, 1e-6, 4, 256, use_combine)
    assert torch.equal(result[0], mixed)
    if use_combine:
        assert torch.equal(result[1], injection)
    else:
        assert result[1].shape == (rows, 0)
    if rows == 1:
        decomposed.assert_called_once()
        native.assert_not_called()
    else:
        native.assert_called_once()
        normalized.assert_not_called()
        decomposed.assert_not_called()
