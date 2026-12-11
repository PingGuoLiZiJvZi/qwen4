"""CPU regression tests for vLLM's hook-bypassing eager capture path."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from dflash_trace.capture import HCCapture


class FakeHC(nn.Module):
    """Materialize the delayed residual, preserving the model's return layout."""

    def combine(self, hidden, block_output, injection):
        return (
            hidden.reshape(-1, 4, 2048)
            + block_output.unsqueeze(1) * injection.unsqueeze(-1)
        ).flatten(1)

    def mix(self, hidden):
        mixed = hidden.reshape(-1, 4, 2048).mean(1)
        return hidden, mixed, hidden.new_ones((len(hidden), 4))

    def combine_and_mix(self, hidden, block_output, injection):
        # Exercise the fallback that calls the separately wrapped combine.
        return self.mix(self.combine(hidden, block_output, injection))


class FakeBlock(nn.Module):
    def __init__(self, has_ple=False):
        super().__init__()
        self.attn_hyper_connection = FakeHC()
        self.has_ple = has_ple
        self.ple = nn.Identity() if has_ple else None


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hc_count=4, hidden_size=2048)
        self.use_hc_sequence_parallel = False
        self.layers = nn.ModuleList([FakeBlock(), FakeBlock(True), FakeBlock()])
        self.hyper_connection_mixer = FakeHC()

    def __call__(self, *args, **kwargs):
        # support_torch_compile uses this path in eager mode. nn.Module's
        # registered pre/post hooks are intentionally never dispatched.
        return self.forward(*args, **kwargs)

    def forward(self, input_ids, positions):
        rows = positions.shape[-1]
        hidden = torch.zeros((rows, 8192))
        block_output = injection = None
        for index, layer in enumerate(self.layers):
            hc = layer.attn_hyper_connection
            if block_output is not None:
                if layer.has_ple:
                    hidden = hc.combine(hidden, block_output, injection)
                    # A deliberate in-place addition verifies that capture
                    # clones the materialized boundary before PLE modifies it.
                    hidden.add_(100)
                    hidden, _, injection = hc.mix(hidden)
                else:
                    hidden, _, injection = hc.combine_and_mix(
                        hidden, block_output, injection
                    )
            else:
                hidden, _, injection = hc.mix(hidden)
            block_output = hidden.new_full((rows, 2048), index + 1)
        _, head_input, _ = self.hyper_connection_mixer.combine_and_mix(
            hidden, block_output, injection
        )
        return head_input


class FakeLanguage(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeBackbone()


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        distributed = types.ModuleType('vllm.distributed')
        distributed.get_tp_group = lambda: SimpleNamespace(rank_in_group=0)
        self.modules = patch.dict(sys.modules, {
            'vllm': types.ModuleType('vllm'),
            'vllm.distributed': distributed,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.npu = SimpleNamespace(is_current_stream_capturing=Mock(return_value=False))
        self.npu_patch = patch.object(torch, 'npu', self.npu, create=True)
        self.npu_patch.start()
        self.addCleanup(self.npu_patch.stop)
        self.language = FakeLanguage()
        self.backbone = self.language.model
        self.captures = []
        self.addCleanup(self._close_captures)

    def _close_captures(self):
        for capture in reversed(self.captures):
            capture.close()

    def make_capture(self, layers=(0, 1, 2)):
        capture = HCCapture(self.language, layers, self.temporary.name)
        self.captures.append(capture)
        # Retain real _before (positions, per-forward reset, eager guard), but
        # avoid export/logit work so these tests need only CPU tensors.
        capture._before = Mock(wraps=capture._before)
        capture._after = Mock()
        return capture

    @staticmethod
    def activate(capture, rows=3):
        capture.begin({'storage_id': 'sample', 'token_ids': list(range(rows))})

    def run_backbone(self, rows=3, keyword=False):
        token_ids, positions = torch.arange(rows), torch.arange(rows)
        if keyword:
            return self.backbone(input_ids=token_ids, positions=positions)
        return self.backbone(token_ids, positions)

    def test_active_forward_runs_callbacks_when_module_hooks_are_bypassed(self):
        module_hook = Mock()
        handle = self.backbone.register_forward_pre_hook(module_hook)
        self.addCleanup(handle.remove)
        capture = self.make_capture()
        self.activate(capture)
        output = self.run_backbone()
        module_hook.assert_not_called()
        capture._before.assert_called_once()
        capture._after.assert_called_once()
        self.assertIs(capture._before.call_args.args[0], self.backbone)
        self.assertIs(capture._after.call_args.args[-1], output)
        torch.testing.assert_close(capture.positions, torch.arange(3))
        self.assertEqual(set(capture.features), {0, 1, 2})

    def test_active_forward_accepts_keyword_model_arguments(self):
        capture = self.make_capture()
        self.activate(capture)
        self.run_backbone(keyword=True)
        self.assertEqual(capture.current_rows, 3)
        torch.testing.assert_close(capture.positions, torch.arange(3))
        capture._after.assert_called_once()

    def test_inactive_forward_produces_no_features_or_output_files(self):
        capture = self.make_capture()
        output = self.run_backbone()
        self.assertEqual(output.shape, (3, 2048))
        self.assertEqual(capture.features, {})
        self.npu.is_current_stream_capturing.assert_not_called()
        self.assertEqual(list(Path(self.temporary.name).rglob('*')), [])

    def test_boundaries_are_next_block_pre_ple_and_final_materialization(self):
        capture = self.make_capture()
        self.activate(capture)
        output = self.run_backbone()
        # Block 0 produces 1; block 1 adds PLE 100 and produces 2;
        # block 2 produces 3. Captures must therefore be 1, 103, 106.
        for block, value in enumerate((1, 103, 106)):
            with self.subTest(block=block):
                torch.testing.assert_close(
                    capture.features[block], torch.full((3, 8192), float(value))
                )
        torch.testing.assert_close(output, torch.full((3, 2048), 106.0))
        self.assertNotIn('combine', self.backbone.layers[0].attn_hyper_connection.__dict__)
        self.assertNotIn('combine_and_mix', self.backbone.layers[0].attn_hyper_connection.__dict__)
        for owner in (self.backbone.layers[1].attn_hyper_connection,
                      self.backbone.layers[2].attn_hyper_connection,
                      self.backbone.hyper_connection_mixer):
            self.assertIn('combine', owner.__dict__)
            self.assertIn('combine_and_mix', owner.__dict__)

    def test_per_forward_reset_removes_old_chunk_rows(self):
        capture = self.make_capture()
        self.activate(capture)
        self.run_backbone(rows=3)
        self.run_backbone(rows=1)
        self.assertEqual(capture.current_rows, 1)
        self.assertTrue(all(value.shape == (1, 8192)
                            for value in capture.features.values()))
        self.assertEqual(capture._before.call_count, 2)
        self.assertEqual(capture._after.call_count, 2)

    def test_close_restores_class_forward_and_both_combine_entries(self):
        original_forward = self.backbone.forward
        owners = [self.backbone.layers[index].attn_hyper_connection for index in (1, 2)]
        owners.append(self.backbone.hyper_connection_mixer)
        originals = [(owner, owner.combine, owner.combine_and_mix) for owner in owners]
        capture = self.make_capture()
        self.activate(capture)
        self.run_backbone()
        capture.close()
        self.captures.remove(capture)
        self.assertIsNone(capture.active)
        self.assertEqual(self.backbone.forward, original_forward)
        self.assertNotIn('forward', self.backbone.__dict__)
        for owner, combine, combine_and_mix in originals:
            self.assertEqual(owner.combine, combine)
            self.assertEqual(owner.combine_and_mix, combine_and_mix)
            self.assertNotIn('combine', owner.__dict__)
            self.assertNotIn('combine_and_mix', owner.__dict__)
        before, after = capture._before.call_count, capture._after.call_count
        self.run_backbone()
        self.assertEqual((capture._before.call_count, capture._after.call_count), (before, after))

    def test_close_preserves_existing_instance_overrides(self):
        forward = Mock(wraps=self.backbone.forward)
        self.backbone.forward = forward
        owner = self.backbone.layers[1].attn_hyper_connection
        combine, combine_and_mix = Mock(wraps=owner.combine), Mock(wraps=owner.combine_and_mix)
        owner.combine, owner.combine_and_mix = combine, combine_and_mix
        capture = self.make_capture(layers=(0,))
        self.activate(capture)
        self.run_backbone()
        capture.close()
        self.captures.remove(capture)
        self.assertIs(self.backbone.forward, forward)
        self.assertIs(owner.combine, combine)
        self.assertIs(owner.combine_and_mix, combine_and_mix)
        self.run_backbone()
        self.assertEqual(forward.call_count, 2)

    def test_eager_guard_rejects_captured_stream_before_model_execution(self):
        capture = self.make_capture()
        self.activate(capture)
        self.npu.is_current_stream_capturing.return_value = True
        with self.assertRaisesRegex(RuntimeError, 'eager'):
            self.run_backbone()
        capture._after.assert_not_called()
        self.assertEqual(capture.features, {})


if __name__ == '__main__':
    unittest.main()
