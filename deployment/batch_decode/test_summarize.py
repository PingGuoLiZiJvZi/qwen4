"""CPU tests for incremental evidence boundaries and matched-result comparisons."""
from datetime import datetime, timezone
import tempfile
from pathlib import Path
import unittest

from deployment.batch_decode import summarize_sweep


def case():
    stamp=int(datetime(2026,12,11,12,0,0,tzinfo=timezone.utc).timestamp()*1e9)
    window={'valid':True,'eligible_for_near_4k_reference':True,
            'window_wall_ns_approx':[stamp+15_000_000_000,stamp+25_000_000_000],
            'context_tokens_min':4096,'context_tokens_max':4224,
            'mean_per_request_decode_tokens_per_s':100.,'aggregate_decode_tokens_per_s':200.,'per_request':[]}
    return {'key':'current-b2-hot-1','requested_batch_size':2,'phase':'hot','repeat':1,'status':'complete',
            'near_4k_decode_window':window,
            'common_full_decode_window':{'window_wall_ns_approx':[stamp,stamp+30_000_000_000]},
            'requests':[{'request_index':index,'received_tokens':4096,
                'usage':{'prompt_tokens':4096,'completion_tokens':4096},'output_token_ids':[index,10,20]}
                for index in range(2)]}


def manifest():
    return {'status':'running','plan':{'batch_sizes':[2,4],'capture_sizes':[2,4,8,16,24,32,48,64]},
            'service_contract':{'mtp_enabled':False},'service_info':{'container_id':'new-epoch-123'},'runs':[case()]}


def log(elapsed=True):
    suffix=', iteration elapsed time: 9.50 ms' if elapsed else ''
    return ('2026-12-11T12:00:20.100000000Z Engine 000: Iteration(100): 0 context requests, 0 context tokens, '
            '2 generation requests, 2 generation tokens'+suffix+', NPU KV cache usage: 2.0%\n'
            '2026-12-11T12:00:21.100000000Z Engine 000: Iteration(101): 1 context requests, 128 context tokens, '
            '2 generation requests, 2 generation tokens, iteration elapsed time: 200.00 ms, NPU KV cache usage: 2.0%\n'
            '2026-12-11T12:00:20.200000000Z **CUDAGraph Stats:**\n'
            '| Unpadded Tokens | Padded Tokens | Num Paddings | Runtime Mode | Count |\n'
            '|-----------------|---------------|--------------|--------------|-------|\n'
            '| 2 | 2 | 0 | CUDAGraphMode.FULL | 1000 |\n')


class IncrementalTests(unittest.TestCase):
    def test_partial_sweep_reports_only_completed_hot_cases(self):
        m=manifest()
        m['runs'].append({'requested_batch_size':4,'phase':'hot','status':'running'})
        out=summarize_sweep.summarize(m,log(),expected_container_prefix='new-epoch')
        self.assertEqual([r['batch'] for r in out['batches']],[2])
        row=out['batches'][0]
        self.assertEqual(row['full_step_client_ms'],10.)
        self.assertEqual(row['native_near4k_timing']['full_decode_iteration_device_ms']['mean'],9.5)
        self.assertTrue(row['native_elapsed_active_in_near4k_window'])
        self.assertTrue(row['dispatch_evidence']['verified'])
        self.assertFalse(row['verdict']['production_target_met'])  # 10ms > B2 8.31ms.

    def test_no_elapsed_cannot_be_reported_as_enabled(self):
        row=summarize_sweep.summarize(manifest(),log(False))['batches'][0]
        self.assertFalse(row['native_elapsed_active_in_near4k_window'])
        self.assertEqual(row['native_near4k_timing']['full_decode_iteration_device_ms']['count'],0)
        self.assertEqual(row['native_near4k_timing']['varying_or_prefill_record_count'],1)
        self.assertIsNone(row['native_worker_mean_vs_client_step_ms'])

    def test_no_log_is_not_dispatch_proof_and_wrong_epoch_rejects(self):
        m=manifest()
        row=summarize_sweep.summarize(m,'')['batches'][0]
        self.assertFalse(row['dispatch_evidence']['verified'])
        self.assertIsNone(row['verdict']['production_target_met'])
        with self.assertRaisesRegex(ValueError,'different service'):
            summarize_sweep.summarize(m,log(),expected_container_prefix='old-epoch')

    def test_matched_token_comparison_uses_request_index_and_finds_length_difference(self):
        current=case();reference=case()
        reference['requests'].reverse()
        same=summarize_sweep.token_comparison(current,reference)
        self.assertTrue(same['all_exact_match'])
        current['requests'][0]['output_token_ids'][1]=99
        current['requests'][1]['output_token_ids'].append(30)
        diff=summarize_sweep.token_comparison(current,reference)
        self.assertEqual(diff['exact_matching_requests'],0)
        self.assertEqual(diff['requests'][0]['first_difference_zero_based'],1)
        self.assertEqual(diff['requests'][1]['first_difference_zero_based'],3)
        self.assertIsNone(diff['requests'][1]['reference_token_at_first_difference'])

    def test_forward_child_ids_are_reported_without_claiming_semantic_identity(self):
        trace={'devices':[{'device':'0','primary_graph':{'model_id':'main'}}],
            'graph_candidates':[{'device':'0','model_id':'child','replay_count':8,'complete_replays':7,
                'stable_complete_task_sequence':True,'graph_forward_device_span_ms':{'mean':.02}}]}
        rows=[{'device':'0','model_id':'child','name':'GatherV2'}]*8
        graph=summarize_sweep.child_graph_evidence(trace,rows)[0]
        self.assertFalse(graph['is_selected_main_forward'])
        self.assertEqual(graph['distinct_task_names'],{'GatherV2':8})
        self.assertIn('inspect actual operator names',graph['identity_scope'])

    def test_does_not_create_reserved_output_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)/'not-yet-created-by-benchmark'
            with self.assertRaises(FileNotFoundError):
                summarize_sweep.write_json(directory/'summary.json',{'status':'waiting'})
            self.assertFalse(directory.exists())

    def test_b1_has_no_invented_target_or_old_reference(self):
        m=manifest();m['plan']['batch_sizes']=[1]
        c=m['runs'][0];c['requested_batch_size']=1;c['requests']=c['requests'][:1]
        row=summarize_sweep.summarize(m,'')['batches'][0]
        self.assertEqual(row['batch'],1)
        self.assertEqual(row['target_full_step_ms'],7.14)
        self.assertIsNone(row['reference_full_step_client_ms'])
        self.assertIsNone(row['verdict']['production_target_met'])

    def test_atomic_output_is_complete_json(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'summary.json'
            summarize_sweep.write_json(p,{'phase':'ready'})
            self.assertEqual(p.read_text(),'{\n  "phase": "ready"\n}\n')
            self.assertFalse(p.with_suffix('.tmp').exists())


if __name__=='__main__':unittest.main()
