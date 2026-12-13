# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.patch.platform import patch_speculative_config  # noqa: F401


def _spec():
    hf_config = SimpleNamespace(dflash_config={"target_layer_ids": [19, 23, 27, 31, 35]})
    draft = SimpleNamespace(architectures=["DFlash2DraftModel"], hf_config=hf_config)
    return SimpleNamespace(method="dflash", draft_model_config=draft)


def test_qwen4_dflash2_preserves_other_config_checks():
    verify = Qwen4ExpForConditionalGenerationConfig.verify_and_update_config
    config = SimpleNamespace(
        speculative_config=_spec(),
        cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hc_count=2, ple_layer_ids=[0], mamba_ssm_dtype="float32"),
            multimodal_config=None,
        ),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False, enable_dbo=False, ubatch_size=1),
    )
    verify(config)
    assert config.cache_config.mamba_ssm_cache_dtype == "float32"
    config.parallel_config.enable_dbo = True
    with pytest.raises(NotImplementedError, match="dual-batch overlap"):
        verify(config)
    config.parallel_config.enable_dbo = False
    config.speculative_config.draft_model_config.architectures = ["DFlashDraftModel"]
    with pytest.raises(NotImplementedError, match="speculative decoding"):
        verify(config)


def test_qwen4_dflash2_reuses_mixed_attention_inputs(monkeypatch):
    pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(model, "get_pp_group", lambda: pp)
    monkeypatch.setattr(model.upstream_model, "get_pp_group", lambda: pp)
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_prefetch_join", lambda: None, raising=False)
    decoder = model.AscendQwen4ExpModel.__new__(model.AscendQwen4ExpModel)
    torch.nn.Module.__init__(decoder)
    decoder.config = SimpleNamespace(hc_count=2, num_hidden_layers=40)
    decoder.start_layer, decoder.end_layer = 0, 40
    decoder.use_hc_sequence_parallel = False
    decoder._mtp_hidden_buffer = None
    inputs = []
    mixes = []

    class Mixer:
        def mix(self, x):
            mixes.append(x)
            return x, x[:, :2] + 2 * x[:, 2:], 1

        def combine_and_mix(self, x, block, injection):
            return self.mix(x + block.repeat(1, 2) * injection)

    def attention(hidden_states):
        inputs.append(hidden_states)
        return torch.ones_like(hidden_states)

    layer_cls = model.upstream_model.Qwen4ExpDecoderLayer
    layer = layer_cls.__new__(layer_cls)
    torch.nn.Module.__init__(layer)
    layer.use_sequence_parallel = layer.use_hc_sequence_parallel = False
    layer.ple = None
    layer.layer_type = "linear_attention"
    layer.linear_attn = attention
    layer.mlp = torch.ones_like
    layer.attn_hyper_connection = layer.mlp_hyper_connection = decoder.hyper_connection_mixer = Mixer()
    decoder.layers = [layer] * 40
    kwargs = dict(input_ids=None, positions=torch.arange(8), inputs_embeds=torch.ones(8, 2))
    baseline = decoder.forward(**kwargs)
    inputs.clear()
    mixes.clear()
    decoder._set_aux_hidden_state_layers(get_eagle3_aux_layers_from_config(_spec()))
    output, taps = decoder.forward(**kwargs)
    torch.testing.assert_close(output, baseline)
    assert len(mixes) == 2 * len(decoder.layers) + 1
    assert len(taps) == 5
    assert all(tensor is inputs[i] for tensor, i in zip(taps, (20, 24, 28, 32, 36)))
