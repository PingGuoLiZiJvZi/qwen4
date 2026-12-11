"""CPU proof that no-tensor eager fallback preserves the real op body."""
import unittest
from unittest.mock import patch
import torch
from dflash_trace.worker_extension import TraceWorkerExtension, register_no_tensor_fallback


class WorkerExtensionTests(unittest.TestCase):
    def test_missing_tensor_dispatch_calls_original_and_preserves_existing_fallback(self):
        calls = []
        schema = torch.library.Library('qwen4_trace_test', 'DEF')
        schema.define('join() -> ()')
        private = torch.library.Library('qwen4_trace_test', 'IMPL', 'PrivateUse1')
        original = lambda: calls.append('original')
        private.impl('join', original)
        fallback = None
        try:
            with self.assertRaises(NotImplementedError):
                torch.ops.qwen4_trace_test.join()
            fallback = register_no_tensor_fallback('qwen4_trace_test', 'join', original)
            torch.ops.qwen4_trace_test.join()
            self.assertEqual(calls, ['original'])
            self.assertIsNone(register_no_tensor_fallback('qwen4_trace_test', 'join', lambda: None))
            torch.ops.qwen4_trace_test.join()
            self.assertEqual(calls, ['original', 'original'])
        finally:
            if fallback is not None:
                fallback._destroy()
            private._destroy()
            schema._destroy()

    def test_named_worker_methods_route_locally_without_callable_serialization(self):
        worker = TraceWorkerExtension()
        calls = (('install', ([1,19,37], '/trace-output')),
                 ('begin', ({'token_ids':[1,2]},)), ('finish', ()),
                 ('verify_head', ([{'file':'chunk.safetensors'}],)), ('close', ()))
        for name, arguments in calls:
            with self.subTest(method=name), patch('dflash_trace.capture.'+name, return_value={'ok':True}) as target:
                value = getattr(worker, 'qwen4_trace_'+name)(*arguments)
                target.assert_called_once_with(worker, *arguments)
                self.assertEqual(value, {'ok':True})


if __name__ == '__main__':
    unittest.main()
