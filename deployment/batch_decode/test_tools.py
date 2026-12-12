"""CPU-only regressions for timing scope, workload identity and runtime evidence."""
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from deployment.batch_decode import analyze, benchmark


def events(times, counts=None, offset=1_796_900_000_000_000_000):
    counts = counts or [1] * len(times)
    result, cumulative = [], 0
    for timestamp, count in zip(times, counts):
        cumulative += count
        result.append({'monotonic_ns': timestamp, 'wall_ns': timestamp + offset,
                       'token_count': count, 'cumulative_tokens': cumulative})
    return result


def request(index, times, counts=None):
    stream = events(times, counts)
    count = stream[-1]['cumulative_tokens']
    return {'request_index': index, 'request_id': f'case-i{index}',
            'request_start_monotonic_ns': 0, 'token_events': stream,
            'received_tokens': count, 'usage': {'prompt_tokens': 4096, 'completion_tokens': count}}


def task(start, duration, model='9', identity='1', name='projection', core='AI_CORE'):
    return {'device': '0', 'model_id': model, 'task_id': identity, 'stream_id': '0',
            'name': name, 'type': name, 'core': core, 'start_us': start,
            'end_us': start + duration, 'duration_us': duration, 'csv_row': int(start + 1),
            'gm_read_write_bytes': None, 'cube_executed_fops': None}


def fixture_kernels():
    rows = []
    for offset in (0, 10000, 20000):
        rows.extend([task(offset, 1000), task(offset + 2000, 1000, identity='2'),
                     task(offset + 3500, 1000, model='4294967295', name='lmhead'),
                     task(offset + 5000, 500, model='4294967295', name='sample'),
                     task(offset + 8000, 1500, model='4294967295', name='metadata')])
    return sorted(rows, key=lambda row: row['start_us'])


class WorkloadTests(unittest.TestCase):
    def test_all_64_actual_batches_ceiling_pad(self):
        captures = benchmark.DEFAULT_BATCHES
        for actual in range(1, 65):
            expected = min(size for size in captures if size >= actual)
            self.assertEqual(benchmark.capture_bucket(actual, captures), expected)
        self.assertEqual(benchmark.capture_bucket(1, captures), 1)
        self.assertEqual(benchmark.capture_bucket(3, captures), 4)
        self.assertEqual(benchmark.capture_bucket(63, captures), 64)
        self.assertIsNone(benchmark.capture_bucket(65, captures))

    def test_documents_distinct_nonrepeating_and_reproducible(self):
        first = benchmark.prompt_text(17, 0, 4096)
        self.assertEqual(first, benchmark.prompt_text(17, 0, 4096))
        self.assertNotEqual(first[:200], benchmark.prompt_text(17, 1, 4096)[:200])
        self.assertEqual(len(first.splitlines()), len(set(first.splitlines())))
        self.assertGreater(len(first), 4096 * 8)

    def test_server_contract_rejects_mtp_and_missing_evidence(self):
        config = {'speculative_config': None, 'scheduler_config': {'max_num_seqs': 64},
                  'model_config': {'max_model_len': 1_048_576},
                  'compilation_config': {'decode_cudagraph_capture_request_sizes': list(benchmark.DEFAULT_BATCHES),
                                         'cudagraph_mode': [2, 0]}}
        self.assertFalse(benchmark.service_contract({'vllm_config': config}, [1, 3, 64],
                         list(benchmark.DEFAULT_BATCHES), 4096, 4096)['mtp_enabled'])
        config['speculative_config'] = {'num_speculative_tokens': 2}
        with self.assertRaisesRegex(ValueError, 'MTP disabled'):
            benchmark.service_contract({'vllm_config': config}, [2], list(benchmark.DEFAULT_BATCHES), 4096, 256)
        del config['speculative_config']
        with self.assertRaisesRegex(ValueError, 'cannot verify'):
            benchmark.service_contract({'vllm_config': config}, [2], list(benchmark.DEFAULT_BATCHES), 4096, 256)

    def test_startup_evidence_rejects_stale_container_and_conflicting_fields(self):
        config = {'speculative_config': None, 'scheduler_config': {'max_num_seqs': 64},
                  'model_config': {'max_model_len': 1048576},
                  'compilation_config': {'decode_cudagraph_capture_request_sizes': [2, 4]}}
        evidence = {'container_id': 'new-container', 'started_at': 'now', 'pid': 12,
                    'origin': 'CPU startup fixture', 'vllm_config': config,
                    'evidence': {'engine_config_line': "speculative_config=None, max_seq_len=1048576, 'decode_cudagraph_capture_request_sizes': [2,4], CUDAGraphMode.FULL_DECODE_ONLY",
                                 'startup_args_line': "{'max_num_seqs':64}", 'startup_graphs_complete': True}}
        live = {'container_id': 'new-container', 'started_at': 'now', 'pid': 12, 'running': True}
        self.assertEqual(benchmark.validate_config_evidence(evidence, live)['runtime_identity_verified'], live)
        with self.assertRaisesRegex(ValueError, 'stale'):
            benchmark.validate_config_evidence(evidence, {**live, 'container_id': 'old-container'})
        evidence['vllm_config']['scheduler_config']['max_num_seqs'] = 8
        with self.assertRaisesRegex(ValueError, 'actual startup'):
            benchmark.validate_config_evidence(evidence, live)

    def test_sse_multiline_and_missing_done(self):
        stream = [b': ping\n', b'\n', b'data: {"choices":\n', b'data: []}\n', b'\n',
                  b'data: [DONE]\n', b'\n']
        self.assertEqual(list(benchmark.sse_payloads(stream)), [{'choices': []}, None])
        with self.assertRaisesRegex(ValueError, 'missing'):
            list(benchmark.sse_payloads([b'data: {}\n', b'\n']))
        with self.assertRaisesRegex(ValueError, 'stream error'):
            list(benchmark.sse_payloads([b'data: {"error":"bad"}\n', b'\n']))

    def test_coalesced_first_event_does_not_invent_token_time(self):
        row = request(0, [1_000_000_000, 2_000_000_000], [3, 2])
        result = benchmark.request_summary(row)
        self.assertEqual(result['decode_tokens'], 2)
        self.assertEqual(result['decode_tokens_per_s'], 2)
        self.assertEqual(result['first_event_tokens'], 3)

    def test_common_decode_window_and_ragged_failure(self):
        rows = [request(0, [10, 20, 30, 40, 50]), request(1, [15, 25, 35, 45, 55])]
        shared = benchmark.common_decode_window(rows, 4096, 1, 2)
        self.assertTrue(shared['valid'])
        self.assertEqual(shared['start_monotonic_ns'], 15)
        self.assertEqual(shared['end_monotonic_ns'], 30)
        self.assertEqual([row['decode_tokens'] for row in shared['per_request']], [2, 1])
        self.assertEqual(shared['context_tokens_min'], 4096)
        ragged = [request(0, [10, 20]), request(1, [30, 40])]
        self.assertFalse(benchmark.common_decode_window(ragged, 4096, 1)['valid'])

    def test_plan_performs_no_network(self):
        with mock.patch.object(benchmark.HTTP, 'open', side_effect=AssertionError('network used')), \
             mock.patch('sys.stdout', new_callable=io.StringIO) as output:
            self.assertEqual(benchmark.main(['--plan', '--batch-sizes', '1,3,63', '--profile']), 0)
            plan = json.loads(output.getvalue())
        self.assertEqual(plan['expected_buckets_for_all_1_to_64']['63'], 64)
        self.assertFalse(plan['device_ops_executed_by_this_tool'])
        self.assertEqual(plan['output_tokens_per_request'], 4096)
        self.assertEqual(plan['extra_profiled_output_tokens_per_request'], 512)
        with mock.patch.object(benchmark.HTTP, 'open', side_effect=AssertionError('network used')), \
             mock.patch('sys.stdout', new_callable=io.StringIO) as hardware_output:
            self.assertEqual(benchmark.main(['--plan', '--profile-only', '--hardware-hbm', '--output-tokens', '512']), 0)
            hardware_plan = json.loads(hardware_output.getvalue())
        self.assertEqual(hardware_plan['hot_runs_per_batch'], 0)
        self.assertEqual(hardware_plan['extra_profiled_runs_per_batch'], 0)
        self.assertEqual(hardware_plan['extra_hardware_hbm_runs_per_batch'], 1)
        self.assertEqual(hardware_plan['extra_hardware_hbm_output_tokens_per_request'], 512)

    def test_independent_requests_and_salts_with_cpu_stub(self):
        payloads = []
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def __iter__(self):
                for token in range(4):
                    yield ('data: ' + json.dumps({'choices': [{'index': 0, 'token_ids': [token]}]}) + '\n').encode()
                    yield b'\n'
                yield b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":4}}\n'
                yield b'\n'
                yield b'data: [DONE]\n'
                yield b'\n'
        class HTTP:
            def open(self, path, data):
                self.assert_path = path
                payloads.append(data)
                return Response()
        result = benchmark.run_batch(HTTP(), [[1, 2], [3, 4]], 'model', 4, 'stub', 2, 1, 2)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(len(payloads), 2)
        self.assertEqual(len({row['cache_salt'] for row in payloads}), 2)
        self.assertEqual({tuple(row['prompt']) for row in payloads}, {(1, 2), (3, 4)})
        self.assertEqual(len(result['requests']), 2)

    def test_profile_never_starts_after_one_request_finished(self):
        class HTTP:
            timeout = 1
            def json(self, *args): raise AssertionError('profile must not start')
        trigger = benchmark.ProfileTrigger(HTTP(), 2, {'trigger_after_tokens': 32,
                      'output_tokens': 128, 'delay_iterations': 2, 'max_iterations': 8})
        trigger.progress(0, 128)
        trigger.request_finished(0)
        trigger.progress(1, 32)
        result = trigger.finish()
        self.assertEqual(result['status'], 'not_started')


class AnalysisTests(unittest.TestCase):
    def test_b1_budget_requires_physical_graph_one(self):
        hot = {'phase': 'hot', 'near_4k_decode_window': {'valid': True,
               'eligible_for_near_4k_reference': True, 'context_tokens_min':4096,
               'context_tokens_max':4224, 'mean_per_request_decode_tokens_per_s':200.}}
        legacy = analyze.verdict(1, True, None, {'verified':True,'expected_padded_requests':2}, None, hot)
        direct = analyze.verdict(1, True, None, {'verified':True,'expected_padded_requests':1}, None, hot)
        self.assertFalse(legacy['target_physical_batch_compatible'])
        self.assertIsNone(legacy['production_target_met'])
        self.assertTrue(direct['production_target_met'])
        self.assertEqual(direct['target_full_decode_step_ms'],7.14)
        self.assertEqual(analyze.TARGET_AI[1],1.05)

    def test_graph_duration_is_secondary_to_complete_device_step(self):
        result = analyze.trace_summary(fixture_kernels())
        device = result['devices'][0]
        self.assertEqual(device['primary_graph']['graph_forward_device_span_ms']['mean'], 3)
        self.assertEqual(device['full_decode_device_cadence_ms']['mean'], 10)
        near = {'near_4k_decode_window': {'eligible_for_near_4k_reference': True,
                                        'context_tokens_min': 4096, 'context_tokens_max': 4224}}
        verdict = analyze.verdict(2, True, None, {'verified': True}, result, None, evidence_case=near)
        self.assertFalse(verdict['full_step_target_met'])
        self.assertEqual(verdict['slowest_rank_full_step_ms'], 10)
        # A 3ms graph must not pass the 8.31ms full-step target.
        self.assertTrue(verdict['forward_graph_alone_never_satisfies_target'])

    def test_dynamic_superkernel_children_are_inside_forward(self):
        rows = fixture_kernels()
        for offset in (0, 10000, 20000):
            rows.append(task(offset + 1200, 200, model='4294967295', name='nested_hc'))
        rows.sort(key=lambda row: row['start_us'])
        device = analyze.trace_summary(rows)['devices'][0]
        period = device['periods'][0]
        self.assertEqual(period['dynamic_id_tasks_inside_forward_count'], 1)
        self.assertAlmostEqual(period['dynamic_id_tasks_inside_forward_sum_ms'], .2)
        self.assertEqual(period['outside_graph_task_count'], 3)
        self.assertAlmostEqual(period['outside_graph_task_sum_ms'], 3)
        self.assertAlmostEqual(period['outside_graph_wall_ms'], 7)
        self.assertNotIn('nested_hc', [r['name'] for r in period['outside_graph_top_tasks']])

    def test_hccl_execution_suffix_does_not_hide_valid_graphs(self):
        rows = fixture_kernels()
        for i, offset in enumerate((0, 10000, 20000)):
            collective = task(offset + 1500, 100, model='9', identity='N/A',
                              name=f'hcom_allReduce__503_{i + 1}_1', core='COMMUNICATION')
            collective.update(stream_id='N/A', type='hcom_allReduce_')
            rows.append(collective)
        rows.sort(key=lambda row: row['start_us'])
        graph = analyze.graph_replays(rows)[0]
        self.assertTrue(graph['stable_complete_task_sequence'])
        self.assertNotEqual(graph['cycles'][0]['raw_task_signature_hash'],
                            graph['cycles'][1]['raw_task_signature_hash'])
        # Removing a real collective must still fail the completeness check.
        rows = [r for r in rows if r['name'] != 'hcom_allReduce__503_2_1']
        self.assertFalse(analyze.graph_replays(rows)[0]['stable_complete_task_sequence'])

    def test_trace_counter_scope_and_csv_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel_details.csv'
            path.write_text('Device_id,Model ID,Task ID,Stream ID,Name,Start Time(us),Duration(us),aic_read_main_memory_datas(KB)\n'
                            '0,9,1,3,test,1000.25\t,4.5,2\n')
            rows = analyze.load_kernels(path)
        self.assertEqual(rows[0]['end_us'], 1004.75)
        self.assertEqual(rows[0]['gm_read_write_bytes'], 2048)
        self.assertIsNone(rows[0]['cube_executed_fops'])

    def test_native_dispatch_requires_matching_actual_pad_and_common_window(self):
        log = ('(APIServer) INFO 12-11 12:00:20 [loggers.py] **CUDAGraph Stats:**\n'
               '| Unpadded Tokens | Padded Tokens | Num Paddings | Runtime Mode | Count |\n'
               '|-----------------|---------------|--------------|--------------|-------|\n'
               '| 3 | 4 | 1 | CUDAGraphMode.FULL | 700 |\n')
        tables = analyze.parse_dispatch_tables(log)
        stamp = tables[0]['log_timestamp_ns']
        self.assertEqual(tables[0]['rows'][0]['count'], 700)
        good = analyze.dispatch_evidence(tables, [stamp - 11_000_000_000, stamp + 1], 3)
        self.assertTrue(good['verified'])
        self.assertEqual(good['expected_padded_requests'], 4)
        self.assertFalse(analyze.dispatch_evidence(tables, None, 3)['verified'])
        self.assertFalse(analyze.dispatch_evidence(tables, [stamp - 9_000_000_000, stamp + 1], 3)['verified'])
        self.assertFalse(analyze.dispatch_evidence(tables, [stamp - 11_000_000_000, stamp + 1], 4)['verified'])
        coverage = analyze.dispatch_coverage(tables)
        self.assertEqual(coverage['observed_bucket_counts']['3']['4'], 700)
        self.assertTrue(coverage['all_observed_mappings_match_ceiling_rule'])
        self.assertFalse(coverage['all_1_to_64_observed'])
        self.assertFalse(coverage['extra_requests_sent'])

    def test_iteration_parser_excludes_prefill_and_wrong_batch(self):
        prefix = '(APIServer) INFO 12-11 12:00:20 [loggers.py] Engine 000: '
        text = '\n'.join([
            prefix + 'Iteration(31): 0 context requests, 0 context tokens, 3 generation requests, 3 generation tokens, iteration elapsed time: 10.56 ms, NPU KV cache usage: 2.0%',
            prefix + 'Iteration(32): 1 context requests, 128 context tokens, 3 generation requests, 3 generation tokens, iteration elapsed time: 99.00 ms, NPU KV cache usage: 2.0%',
            prefix + 'Iteration(33): 0 context requests, 0 context tokens, 2 generation requests, 2 generation tokens, iteration elapsed time: 7.00 ms, NPU KV cache usage: 2.0%'])
        rows = analyze.parse_iteration_logs(text)
        self.assertEqual(len(rows), 3)
        stamp = rows[0]['log_timestamp_ns']
        result = analyze.iteration_evidence(rows, [stamp - 2_000_000_000, stamp + 2_000_000_000], 3)
        self.assertEqual(result['full_decode_iteration_device_ms']['mean'], 10.56)
        self.assertEqual(result['record_count'], 1)
        self.assertEqual(len(result['varying_or_prefill_records']), 2)
        precise_line = '2026-12-11T12:00:20.250000123Z ' + text.splitlines()[0]
        precise_rows = analyze.parse_iteration_logs(precise_line)
        self.assertEqual(precise_rows[0]['log_timestamp_ns'] - stamp, 250_000_123)
        self.assertEqual(precise_rows[0]['timestamp_resolution_ns'], 1)
        narrow = [stamp + 200_000_000, stamp + 300_000_000]
        self.assertEqual(analyze.iteration_evidence(precise_rows, narrow, 3, .01)['record_count'], 1)
        self.assertEqual(analyze.iteration_evidence(rows, narrow, 3, .01)['record_count'], 0)

    def test_optional_runtime_rows_require_exact_query_shape_and_full_scope(self):
        row = {'rank': 0, 'request_ids': ['case-0', 'case-1', 'case-2'],
               'num_actual_requests': 3, 'padded_num_requests': 4, 'is_decode': True,
               'query_lens': [1, 1, 1], 'seq_lens': [4096, 4097, 4098],
               'num_speculative_tokens': 0, 'forward_device_ms': 4., 'full_step_device_ms': 5.,
               'timing_scope': 'forward_only'}
        result = analyze.runtime_summary([row], 3, case_key='case')
        self.assertTrue(result['verified'])
        self.assertEqual(result['ranks']['0']['full_step_device_ms']['count'], 0)
        bad = {**row, 'query_lens': [3, 3, 3]}
        self.assertFalse(analyze.runtime_summary([bad], 3)['verified'])

    def test_physical_hbm_ai_credits_only_boundary_safe_steps(self):
        model = {'batches': {'2': {'useful_flops_per_step_per_rank': 1000}}}
        hbm = {'physical_hbm': True, 'window_wall_ns': [1, 2], 'completed_decode_steps': 100,
               'actual_batch_size': 2, 'ranks': [{'rank': 0, 'read_bytes': 40000, 'write_bytes': 10000}],
               'provenance': {'kind': 'counter fixture'}, 'conservative_boundary_uncertainty_steps': 2}
        result = analyze.intensity_report(2, model, None, hbm)['measured_physical_hbm']['ranks'][0]
        self.assertAlmostEqual(result['estimated_useful_flops_per_measured_hbm_byte'], 2)
        self.assertAlmostEqual(result['estimated_useful_flops_per_measured_hbm_byte_boundary_lower'], 1.96)
        with self.assertRaisesRegex(ValueError, 'boundary uncertainty'):
            analyze.intensity_report(2, model, None, {**hbm, 'conservative_boundary_uncertainty_steps': 101})

    def test_ai_never_uses_padding_flops_or_calls_gm_physical_hbm(self):
        model = {'provenance': 'unit-test shape formula, not measured',
                 'batches': {'3': {'useful_flops_per_step_per_rank': 12., 'num_experts': 256, 'top_k': 8}}}
        hbm = {'physical_hbm': True, 'window_wall_ns': [1, 2], 'completed_decode_steps': 2,
               'actual_batch_size': 3, 'provenance': 'CPU fixture; parser test only',
               'ranks': [{'rank': 0, 'read_bytes': 10., 'write_bytes': 2.}]}
        result = analyze.intensity_report(3, model, None, hbm)
        self.assertEqual(result['measured_physical_hbm']['ranks'][0]['estimated_useful_flops_per_measured_hbm_byte'], 2.)
        self.assertIsNone(result['estimated_useful_flops_per_estimated_hbm_byte'])
        self.assertGreater(result['expected_expert_union_per_layer_estimate'], 8)
        self.assertIsNone(result['actual_expert_union'])
        with self.assertRaisesRegex(ValueError, 'physical_hbm'):
            analyze.intensity_report(3, model, None, {**hbm, 'physical_hbm': False})

    def test_context_above_reference_does_not_pass(self):
        near = {'near_4k_decode_window': {'eligible_for_near_4k_reference': False,
                                        'context_tokens_min': 4096, 'context_tokens_max': 8191}}
        result = analyze.verdict(2, True, None, {'verified': True}, analyze.trace_summary(fixture_kernels()),
                                 None, evidence_case=near)
        self.assertIsNone(result['full_step_target_met'])
        self.assertFalse(result['near_4k_context_window_eligible'])


if __name__ == '__main__':
    unittest.main()
