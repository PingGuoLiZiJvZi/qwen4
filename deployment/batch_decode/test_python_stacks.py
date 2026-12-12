"""CPU fixtures: all-request barrier, exact prompts, bounded collectors and epoch rejection."""
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from deployment.batch_decode import python_stacks as stacks


def worker_rows():
    return [{'worker_index':i,'host_pid':123+i,'tp_rank':i,
             'process':{'start_time_ticks':100+i}} for i in range(2)]


class FakeProcess:
    def __init__(self,command,entered):
        self.command=command;self.entered=entered
    def wait(self,timeout=None):
        self.entered.append(self.command)
        Path(self.command[-1]).write_text(json.dumps({'shared':{'frames':[{'name':'f'}]},
            'profiles':[{'name':'Thread MainThread','type':'sampled','samples':[[0]],'weights':[1]}]}))
        return 0


class StackCaptureTests(unittest.TestCase):
    def test_plan_has_zero_HTTP_Docker_or_attachment(self):
        with mock.patch.object(stacks.subprocess,'Popen',side_effect=AssertionError('attachment')), \
             mock.patch.object(stacks.subprocess,'check_output',side_effect=AssertionError('command')), \
             mock.patch.object(stacks.subprocess,'run',side_effect=AssertionError('command')), \
             mock.patch.object(stacks.benchmark.HTTP,'open',side_effect=AssertionError('HTTP')), \
             mock.patch('sys.stdout',new_callable=io.StringIO) as out:
            self.assertEqual(stacks.main(['--plan']),0)
        plan=json.loads(out.getvalue())
        self.assertEqual((plan['batch'],plan['input_tokens_each'],plan['output_tokens_each']),(2,4096,4096))
        self.assertEqual(plan['trigger_after_tokens_each'],64)
        self.assertFalse(plan['performance_acceptance_eligible'])
        self.assertIn('--nonblocking',plan['collector_commands'][0])
        self.assertIn('--idle',plan['collector_commands'][0])

    def test_reference_hash_mismatch_or_duplicate_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'reference.json'
            prompts=[[1]*4096,[2]*4096]
            p.write_text(json.dumps({'prompts':prompts,'prompt_sha256':['wrong','wrong']}))
            with self.assertRaisesRegex(ValueError,'fingerprints'):stacks.reference_prompts(p)
            p.write_text(json.dumps({'prompts':[prompts[0]]*2,'prompt_sha256':['wrong','wrong']}))
            with self.assertRaisesRegex(ValueError,'distinct'):stacks.reference_prompts(p)

    def test_no_attachment_until_both_requests_reach_barrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            entered=[];validated=threading.Event()
            def validate():validated.set();return {'running':True}
            def spawn(command,**kwargs):return FakeProcess(command,entered)
            def sched(_):return {'runtime_ns':10,'runqueue_wait_ns':2,'timeslices':1}
            trigger=stacks.PythonStackTrigger(Path(tmp),worker_rows(),Path('/fake/py-spy'),2,1000,64,validate,
                spawn=spawn,read_schedstat=sched)
            trigger.progress(0,200)
            trigger.progress(1,63)
            self.assertFalse(validated.is_set())
            trigger.progress(1,64)
            self.assertTrue(validated.wait(timeout=2))
            trigger.thread.join(timeout=2)
            result=trigger.finish()
            self.assertEqual(result['status'],'complete')
            self.assertEqual(len(entered),2)
            self.assertEqual(result['client_token_counts_at_trigger'],[200,64])
            self.assertEqual(result['requests_finished_by_collector_end'],[])
            self.assertFalse(result['performance_acceptance_eligible'])
            self.assertEqual(result['workers'][0]['schedstat_delta']['runtime_ns'],0)

    def test_finished_before_barrier_never_validates_or_spawns(self):
        with tempfile.TemporaryDirectory() as tmp:
            forbidden=mock.Mock(side_effect=AssertionError('unexpected attach/probe'))
            trigger=stacks.PythonStackTrigger(Path(tmp),worker_rows(),Path('/fake/py-spy'),2,250,64,forbidden,spawn=forbidden)
            trigger.progress(0,64);trigger.request_finished(0);trigger.progress(1,64)
            self.assertEqual(trigger.finish()['status'],'not_started')
            forbidden.assert_not_called()

    def test_changed_epoch_rejects_attachment(self):
        with tempfile.TemporaryDirectory() as tmp:
            forbidden=mock.Mock(side_effect=AssertionError('attachment'))
            def validate():raise ValueError('stale service identity')
            trigger=stacks.PythonStackTrigger(Path(tmp),worker_rows(),Path('/fake/py-spy'),2,1000,64,validate,spawn=forbidden)
            trigger.progress(0,64);trigger.progress(1,64)
            trigger.thread.join(timeout=2)
            result=trigger.finish()
            self.assertEqual(result['status'],'failed')
            self.assertIn('stale service identity',result['error'])
            forbidden.assert_not_called()

    def test_pid_reuse_or_worker_change_is_rejected(self):
        before=worker_rows();after=worker_rows();after[0]['process']['start_time_ticks']+=1
        with self.assertRaisesRegex(ValueError,'start time changed'):stacks.worker_identity_equal(before,after)

    def test_context_is_enclosing_stream_window_not_exact_sample_time(self):
        case={'requests':[{'request_index':i,'token_events':[{'monotonic_ns':10,'cumulative_tokens':64+i},
            {'monotonic_ns':30,'cumulative_tokens':240+i}]}for i in range(2)]}
        result=stacks.collector_context(case,{'collector_launch_monotonic_ns':20,'collector_end_monotonic_ns':40})
        self.assertEqual(result['context_tokens_min'],4159)
        self.assertEqual(result['context_tokens_max'],4336)
        self.assertEqual([r['streamed_token_advance'] for r in result['per_request']],[176,176])
        self.assertIn('no fake exact',result['scope'])

    def test_sampling_lag_invalidates_nominal_time(self):
        health=stacks.sampling_health('py-spy> 1.86s behind in sampling\npy-spy> 13.20s behind in sampling\nSamples: 100 Errors: 7')
        self.assertEqual(health['maximum_reported_sampling_lag_s'],13.2)
        self.assertEqual(health['collector_errors'],7)
        self.assertFalse(health['recorded_sampling_clock_usable_for_quantitative_time'])
        self.assertFalse(health['sample_fractions_are_measured_wall_time'])
        self.assertIsNone(stacks.sampling_health('Samples: 100 Errors: 0')['recorded_sampling_clock_usable_for_quantitative_time'])

    def test_empty_stack_export_is_not_accepted_as_a_valid_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'worker-0.json'
            p.with_suffix('.log').write_text('Samples: 1 Errors: 0\n')
            data={'shared':{'frames':[{'name':'f'}]},'profiles':[{'name':'Thread MainThread',
                'type':'sampled','samples':[[]],'unit':'seconds','startValue':0,'endValue':2}]}
            p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'no valid nonempty'):stacks.stack_file_summary(p)
            data['profiles'][0]['samples']=[[0],[]]
            p.write_text(json.dumps(data))
            self.assertEqual(stacks.stack_file_summary(p)['valid_main_thread_samples'],1)

    def test_run_batch_external_trigger_protocol_preserves_full_requests(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*_):pass
            def __iter__(self):
                # CPU fixture emits actual 4096 token IDs in two chunks; no API.
                for count in (64,4032):
                    yield b'data: '+json.dumps({'choices':[{'index':0,'token_ids':[1]*count}]}).encode()+b'\n'
                    yield b'\n'
                yield b'data: '+json.dumps({'choices':[],'usage':{'prompt_tokens':4096,'completion_tokens':4096}}).encode()+b'\n'
                yield b'\n';yield b'data: [DONE]\n';yield b'\n'
        class HTTP:
            def open(self,*_):return Response()
        class Trigger:
            def __init__(self):self.counts={};self.finished=set()
            def progress(self,index,count):self.counts[index]=count
            def request_finished(self,index):self.finished.add(index)
            def finish(self):return {'status':'fixture','counts':self.counts,'finished':sorted(self.finished)}
        trigger=Trigger()
        result=stacks.benchmark.run_batch(HTTP(),[[1]*4096,[2]*4096],stacks.benchmark.DEFAULT_MODEL,
            4096,'fixture',4096,32,128,external_trigger=trigger)
        self.assertEqual(result['status'],'complete')
        self.assertEqual([r['received_tokens'] for r in result['requests']],[4096,4096])
        self.assertEqual(result['hardware']['finished'],[0,1])

if __name__=='__main__':unittest.main()
