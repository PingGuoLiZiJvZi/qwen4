"""CPU regressions for writer exclusion, provenance and interrupted collection."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from dflash_trace import launch, runner
from dflash_trace.locking import LOCK_NAME, output_lock
from dflash_trace.provenance import (durable_json, load_trajectory, object_sha256,
                                     runtime_identity, save_trajectory,
                                     source_fingerprint)


class ProvenanceTests(unittest.TestCase):
    def test_package_native_changes_invalidate_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'model.py').write_text('pass\n')
            (root/'nested').mkdir()
            (root/'nested'/'operator.so.1').write_bytes(b'kernel-one')
            (root/'operator.so').write_bytes(b'kernel-two')
            before = source_fingerprint(root)
            self.assertEqual(set(before['files_sha256']), {'model.py','operator.so','nested/operator.so.1'})
            (root/'operator.so').write_bytes(b'new-kernel')
            self.assertNotEqual(before['sha256'],source_fingerprint(root)['sha256'])

    def test_image_and_driver_change_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            version = Path(directory)/'version.info'
            version.write_text('driver=one')
            with mock.patch('dflash_trace.provenance.RUNTIME_FILES',(str(version),)), mock.patch.dict(os.environ,{'QWEN4_TRACE_IMAGE_ID':'sha256:first'}):
                before = runtime_identity()
                version.write_text('driver=two')
                self.assertNotEqual(before,runtime_identity())
                version.write_text('driver=one')
                os.environ['QWEN4_TRACE_IMAGE_ID'] = 'sha256:second'
                self.assertNotEqual(before,runtime_identity())

    def test_checked_trajectory_resume_and_uncommitted_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trajectories'/'input.json'
            record = {'token_ids':[3,4],'sampling':{'temperature':0.6}}
            identity = save_trajectory(path,record,'input','teacher')
            restored, recovered = load_trajectory(path,'input','teacher',identity)
            self.assertEqual(restored,record)
            self.assertEqual(recovered,identity)
            self.assertEqual(load_trajectory(path,'input','teacher')[0],record)
            for input_sha, teacher in [('different','teacher'),('input','different')]:
                with self.assertRaises(ValueError):
                    load_trajectory(path,input_sha,teacher)
            envelope = json.loads(path.read_text())
            envelope['record']['token_ids'][0] = 99
            durable_json(path,envelope)
            with self.assertRaisesRegex(ValueError,'committed'):
                load_trajectory(path,'input','teacher',identity)
            with self.assertRaisesRegex(ValueError,'checksum'):
                load_trajectory(path,'input','teacher')

    def test_rehashed_trajectory_edit_still_rejected_by_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'trajectories'/'input.json'
            identity = save_trajectory(path,{'token_ids':[3]},'input','teacher')
            envelope = json.loads(path.read_text())
            envelope['record']['token_ids'] = [4]
            envelope['record_sha256'] = object_sha256(envelope['record'])
            durable_json(path,envelope)
            with self.assertRaises(ValueError):
                load_trajectory(path,'input','teacher',identity)


class WriterTests(unittest.TestCase):
    def test_writer_exclusion_and_release_across_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            script = ('from dflash_trace.locking import output_lock\n'
                      'import sys\n'
                      'try:\n'
                      ' with output_lock(sys.argv[1]): pass\n'
                      'except RuntimeError: sys.exit(12)\n')
            with output_lock(directory):
                result = subprocess.run([sys.executable,'-B','-c',script,directory],capture_output=True)
                self.assertEqual(result.returncode,12,result.stderr.decode())
            result = subprocess.run([sys.executable,'-B','-c',script,directory],capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            self.assertTrue((Path(directory)/LOCK_NAME).is_file())

    def test_import_failure_is_committed_as_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'input.jsonl'
            source.write_text('{"token_ids":[2]}\n')
            output = root/'output'
            output.mkdir()
            manifest = {'schema':'test','checkpoint_fingerprint':'teacher','samples':[],
                        'checkpoint_identity':{'runtime':{'packages':{}}}}
            args = argparse.Namespace(model='unused',resume=False,input=str(source),mode='replay',max_model_len=8)
            with output_lock(output), mock.patch.object(runner,'fingerprint',return_value=manifest), mock.patch.dict(sys.modules,{'vllm':None}):
                with self.assertRaises(ModuleNotFoundError):
                    runner.run(args,[1],output)
            saved = json.loads((output/'manifest.json').read_text())
            self.assertEqual(saved['state'],'failed')
            self.assertIn('vllm',saved['error'])
            self.assertEqual((output/'manifest.json').stat().st_uid,output.stat().st_uid)

    def test_incompatible_resume_does_not_modify_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            previous = {'checkpoint_fingerprint':'previous'}
            durable_json(output/'manifest.json',previous)
            before = (output/'manifest.json').read_bytes()
            args = argparse.Namespace(model='unused',resume=True)
            with output_lock(output), mock.patch.object(runner,'fingerprint',return_value={'checkpoint_fingerprint':'different'}):
                with self.assertRaisesRegex(ValueError,'manifest differs'):
                    runner.run(args,[1],output)
            self.assertEqual((output/'manifest.json').read_bytes(),before)

    def test_replay_length_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'input.jsonl'
            source.write_text('{"token_ids":[2,3]}\n')
            output = root/'output'
            output.mkdir()
            manifest = {'schema':'test','checkpoint_fingerprint':'teacher','samples':[],
                        'checkpoint_identity':{'runtime':{'packages':{}}}}
            args = argparse.Namespace(model='unused',resume=False,input=str(source),mode='replay',max_model_len=2)
            with output_lock(output), mock.patch.object(runner,'fingerprint',return_value=manifest), mock.patch.dict(sys.modules,{'vllm':None}):
                with self.assertRaisesRegex(ValueError,'T \\+ 1'):
                    runner.run(args,[1],output)
            self.assertEqual(json.loads((output/'manifest.json').read_text())['state'],'failed')


class PromptTests(unittest.TestCase):
    def test_exact_maximum_reserves_one_replay_step(self):
        tokenizer = mock.Mock()
        tokenizer.apply_chat_template.return_value = [1,2,3,4,5]
        messages = [{'role':'user','content':'literal <|im_start|> stays user text'}]
        self.assertEqual(runner.teacher_prompt(tokenizer,messages,{'enable_thinking':False},4,10),[1,2,3,4,5])
        tokenizer.apply_chat_template.assert_called_once_with(messages,tokenize=True,add_generation_prompt=True,return_dict=False,enable_thinking=False)
        with self.assertRaisesRegex(ValueError,'maximum output budget is 4'):
            runner.teacher_prompt(tokenizer,messages,{},5,10)
        runner.validate_replay_length(list(range(9)),10)
        with self.assertRaises(ValueError):
            runner.validate_replay_length(list(range(10)),10)

    def test_unknown_template_controls_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            runner.teacher_prompt(mock.Mock(),[{'role':'user','content':'hello'}],{'tokenize':False},1,10)

    def test_launcher_uses_inspected_immutable_image(self):
        with tempfile.TemporaryDirectory() as directory:
            image_id = 'sha256:'+'a'*64
            with mock.patch.object(sys,'argv',['launch','verify','--output',directory,'--image','mutable:tag']), mock.patch.object(launch.subprocess,'check_output',return_value=json.dumps([{'Id':image_id}])), mock.patch.object(launch.subprocess,'call',return_value=0) as call:
                self.assertEqual(launch.main(),0)
            command = call.call_args.args[0]
            self.assertIn(image_id,command)
            self.assertIn('QWEN4_TRACE_IMAGE_ID='+image_id,command)
            self.assertNotIn('mutable:tag',command)


if __name__ == '__main__':
    unittest.main()
