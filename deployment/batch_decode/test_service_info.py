"""CPU-only checks for the HTTP-404 fallback's live identity and endpoint proof."""
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error

from deployment.batch_decode import benchmark, service_info

MODEL = benchmark.DEFAULT_MODEL


def startup():
    return '\n'.join([
        "2026-12-11T13:21:20Z (APIServer pid=1) non-default args: {'max_num_seqs': 64}",
        '2026-12-11T13:22:24Z (EngineCore pid=107) Initializing a V1 LLM engine with config: '
        f'model=x, max_seq_len=1048576, tensor_parallel_size=2, served_model_name={MODEL}, '
        "speculative_config=None, compilation_config={'cudagraph_mode': CUDAGraphMode.FULL_DECODE_ONLY, "
        "'decode_cudagraph_capture_request_sizes': [1, 2, 4, 8, 16, 24, 32, 48, 64]}",
        '2026-12-11T13:35:45Z (Worker_TP0 pid=108) Graph capturing finished in 70 secs',
        '2026-12-11T13:35:46Z (Worker_TP1 pid=109) Graph capturing finished in 71 secs',
        '2026-12-11T13:36:08Z (APIServer pid=1) Starting vLLM server on http://0.0.0.0:8000',
        '2026-12-11T13:36:09Z (APIServer pid=1) Application startup complete.',
    ])


def live():
    return {'container_id': 'current-container', 'container_name': 'qwen4-bf16-tp2',
            'started_at': '2026-12-11T13:21:18.349974499Z', 'running': True,
            'pid': 1726431, 'network_mode': 'bridge',
            'ports': {'8000/tcp': [{'HostIp': '0.0.0.0', 'HostPort': '8000'}]},
            'environment': {'MAX_NUM_SEQS': '64', 'MTP_TOKENS': '0'}}


def models():
    return {'data': [{'id': MODEL, 'max_model_len': 1048576}]}


def evidence():
    identity = live()
    return {**service_info.parse_startup(startup()),
            **{key: identity[key] for key in ('container_id', 'container_name', 'started_at', 'pid')},
            'origin': 'actual startup evidence fixture', 'base_url': 'http://127.0.0.1:8000'}


class HTTP:
    def __init__(self, base='http://127.0.0.1:8000', status=404, result=None):
        self.base = base
        self.status = status
        self.result = result
        self.paths = []

    def json(self, path):
        self.paths.append(path)
        if path == '/server_info?config_format=json':
            if self.status:
                raise benchmark.HTTPStatusError(path, self.status, 'fixture')
            return self.result
        if path == '/v1/models':
            return models() if self.result is None else self.result
        raise AssertionError(f'Unexpected HTTP path (inference is forbidden): {path}')


class AutomaticEvidenceTests(unittest.TestCase):
    def test_real_server_info_needs_no_docker(self):
        http = HTTP(status=0, result={'vllm_config': {'real': True}})
        with mock.patch.object(service_info, 'inspect_container', side_effect=AssertionError('Docker used')):
            self.assertEqual(benchmark.load_service_info(http, None), http.result)
        self.assertEqual(http.paths, ['/server_info?config_format=json'])

    def test_default_loopback_404_records_current_epoch_and_port_without_inference(self):
        http = HTTP()
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(service_info, 'inspect_container', side_effect=[live(), live()]) as inspect, \
                mock.patch.object(service_info, 'docker_logs', return_value=startup()) as logs:
            output = Path(temp)
            result = benchmark.load_service_info(http, None, evidence_dir=output)
            persisted = json.loads((output / 'service-config-evidence.json').read_text())
        self.assertIn('automatic live Docker', result['config_source'])
        self.assertEqual(result['runtime_identity_verified']['pid'], live()['pid'])
        self.assertEqual(persisted['container_id'], live()['container_id'])
        self.assertEqual(persisted['evidence']['startup_completed_tp_ranks'], [0, 1])
        self.assertTrue(persisted['endpoint_binding']['verified'])
        self.assertEqual(persisted['endpoint_binding']['published_host_port'], 8000)
        self.assertEqual(http.paths, ['/server_info?config_format=json', '/v1/models'])
        self.assertEqual(inspect.call_count, 2)
        logs.assert_called_once_with(live())
        contract = benchmark.service_contract(result, list(benchmark.DEFAULT_BATCHES),
                                              list(benchmark.DEFAULT_BATCHES), 4096, 4096)
        self.assertFalse(contract['mtp_enabled'])

    def test_remote_404_cannot_substitute_local_docker(self):
        with mock.patch.object(service_info, 'inspect_container', side_effect=AssertionError('Docker used')):
            with self.assertRaisesRegex(ValueError, 'loopback'):
                benchmark.load_service_info(HTTP('http://192.0.2.8:8000'), None)

    def test_non_404_errors_are_not_hidden_by_docker(self):
        for status in (401, 403, 500):
            with self.subTest(status=status), \
                    mock.patch.object(service_info, 'inspect_container', side_effect=AssertionError('Docker used')):
                with self.assertRaises(benchmark.HTTPStatusError) as caught:
                    benchmark.load_service_info(HTTP(status=status), None)
                self.assertEqual(caught.exception.status_code, status)

    def test_wrong_container_port_is_rejected_before_model_query(self):
        identity = live()
        identity['ports']['8000/tcp'][0]['HostPort'] = '9000'
        http = HTTP()
        with mock.patch.object(service_info, 'inspect_container', return_value=identity), \
                mock.patch.object(service_info, 'docker_logs', return_value=startup()):
            with self.assertRaisesRegex(ValueError, 'not published'):
                benchmark.load_service_info(http, None)
        self.assertEqual(http.paths, ['/server_info?config_format=json'])

    def test_restart_or_pid_change_during_snapshot_is_rejected(self):
        for key, changed in (('container_id', 'replacement'), ('started_at', 'later'), ('pid', 999), ('running', False)):
            with self.subTest(field=key), tempfile.TemporaryDirectory() as temp, \
                    mock.patch.object(service_info, 'inspect_container', side_effect=[live(), {**live(), key: changed}]), \
                    mock.patch.object(service_info, 'docker_logs', return_value=startup()):
                with self.assertRaisesRegex(ValueError, 'identity changed'):
                    benchmark.load_service_info(HTTP(), None, evidence_dir=Path(temp))
                self.assertFalse((Path(temp) / 'service-config-evidence.json').exists())

    def test_live_models_context_mismatch_rejects_snapshot(self):
        http = HTTP(result={'data': [{'id': MODEL, 'max_model_len': 8192}]})
        with mock.patch.object(service_info, 'inspect_container', return_value=live()), \
                mock.patch.object(service_info, 'docker_logs', return_value=startup()):
            with self.assertRaisesRegex(ValueError, 'live /v1/models'):
                benchmark.load_service_info(http, None)

    def test_all_rank_capture_and_current_engine_generation_required(self):
        invalid = [startup().replace('(Worker_TP1', '(OtherProcess'),
                   startup() + '\n' + startup().splitlines()[1],
                   startup().replace('speculative_config=None', 'speculative_config=SpeculativeConfig()'),
                   startup().replace('Application startup complete.', 'Application startup pending.')]
        for log in invalid:
            with self.subTest(log=log):
                with self.assertRaises(ValueError):
                    service_info.parse_startup(log)

    def test_missing_actual_startup_fields_cannot_be_replaced_by_environment(self):
        for token in ("'max_num_seqs': 64", 'max_seq_len=1048576',
                      "'decode_cudagraph_capture_request_sizes'", 'tensor_parallel_size=2'):
            with self.subTest(missing=token):
                with self.assertRaisesRegex(ValueError, 'actual startup'):
                    service_info.parse_startup(startup().replace(token, 'omitted'))

    def test_docker_inspect_filters_environment_and_rejects_stopped_pid(self):
        raw = {**live(), 'container_name': '/qwen4-bf16-tp2',
               'environment': ['MAX_NUM_SEQS=64', 'MTP_TOKENS=0', 'PRIVATE_TOKEN=do-not-record']}
        with mock.patch.object(service_info, 'command_text', return_value=json.dumps(raw)):
            result = service_info.inspect_container('qwen4-bf16-tp2')
        self.assertEqual(result['container_name'], 'qwen4-bf16-tp2')
        self.assertEqual(result['environment'], {'MAX_NUM_SEQS': '64', 'MTP_TOKENS': '0'})
        for overrides in ({'running': False}, {'pid': 0}, {'pid': '1726431'}):
            with self.subTest(overrides=overrides), \
                    mock.patch.object(service_info, 'command_text', return_value=json.dumps({**raw, **overrides})):
                with self.assertRaisesRegex(ValueError, 'ID/StartedAt/PID'):
                    service_info.inspect_container('qwen4-bf16-tp2')

    def test_startup_docker_logs_include_stderr_but_inspect_remains_json_only(self):
        with mock.patch.object(service_info.subprocess, 'check_output', return_value='actual log') as output:
            self.assertEqual(service_info.docker_logs(live()), 'actual log')
        command = output.call_args.args[0]
        self.assertEqual(command[-3:], ['--since', live()['started_at'], live()['container_id']])
        self.assertEqual(output.call_args.kwargs['stderr'], subprocess.STDOUT)
        with mock.patch.object(service_info.subprocess, 'check_output', return_value='{}') as output:
            service_info.command_text(['docker', 'inspect'])
        self.assertEqual(output.call_args.kwargs['stderr'], subprocess.PIPE)

    def test_ipv4_ipv6_binding_and_localhost_ambiguity(self):
        identity = live()
        self.assertTrue(service_info.verify_port_binding('http://127.0.0.1:8000', identity,
                                                        'http://0.0.0.0:8000')['verified'])
        with mock.patch.object(service_info.socket, 'getaddrinfo', return_value=[
                (None, None, None, None, ('127.0.0.1', 8000)),
                (None, None, None, None, ('::1', 8000))]):
            with self.assertRaisesRegex(ValueError, 'localhost is ambiguous'):
                service_info.verify_port_binding('http://localhost:8000', identity, 'http://0.0.0.0:8000')
        identity['ports']['8000/tcp'].append({'HostIp': '::', 'HostPort': '8000'})
        self.assertTrue(service_info.verify_port_binding('http://[::1]:8000', identity,
                                                        'http://[::]:8000')['verified'])

    def test_host_network_and_unrelated_url_scope_are_not_guessed(self):
        with self.assertRaisesRegex(ValueError, 'host-network'):
            service_info.verify_port_binding('http://127.0.0.1:8000', {**live(), 'network_mode': 'host'},
                                             'http://0.0.0.0:8000')
        for url in ('http://user:password@127.0.0.1:8000', 'http://127.0.0.1:8000/v1',
                    'http://127.0.0.1:8000?x=1', 'ftp://127.0.0.1:8000'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                service_info.local_addresses(url)

    def test_http_error_preserves_status_for_only_404_fallback(self):
        http = benchmark.HTTP('http://127.0.0.1:8000', 1)
        http.local.opener = mock.Mock()
        error = urllib.error.HTTPError(http.base + '/server_info', 404, 'not found', {}, io.BytesIO(b'missing route'))
        http.local.opener.open.side_effect = error
        with self.assertRaises(benchmark.HTTPStatusError) as caught:
            http.json('/server_info?config_format=json')
        self.assertEqual(caught.exception.status_code, 404)
        self.assertIs(caught.exception.__cause__, error)


class ExplicitEvidenceTests(unittest.TestCase):
    def write(self, temp, info):
        path = Path(temp) / 'explicit.json'
        path.write_text(json.dumps(info))
        return path

    def test_explicit_local_evidence_still_requires_live_identity_and_endpoint(self):
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(service_info, 'inspect_container', side_effect=[live(), live()]):
            path = self.write(temp, evidence())
            http = HTTP()
            result = benchmark.load_service_info(http, path)
        self.assertTrue(result['endpoint_binding']['verified'])
        self.assertEqual(result['runtime_identity_verified']['pid'], live()['pid'])
        self.assertEqual(http.paths, ['/v1/models'])

    def test_explicit_stale_or_missing_pid_evidence_rejected(self):
        for overrides in ({'container_id': 'stale'}, {'started_at': 'old'}, {'pid': None}, {'pid': 42}):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as temp, \
                    mock.patch.object(service_info, 'inspect_container', return_value=live()):
                path = self.write(temp, {**evidence(), **overrides})
                with self.assertRaisesRegex(ValueError, 'stale'):
                    benchmark.load_service_info(HTTP(), path)

    def test_explicit_remote_evidence_requires_exact_endpoint_not_local_guess(self):
        base = 'http://192.0.2.8:8000'
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(service_info, 'inspect_container', return_value=live()):
            path = self.write(temp, evidence())
            with self.assertRaisesRegex(ValueError, 'exact base_url'):
                benchmark.load_service_info(HTTP(base), path)
            path = self.write(temp, {**evidence(), 'base_url': base})
            result = benchmark.load_service_info(HTTP(base), path)
        self.assertIn('explicit remote endpoint', result['endpoint_binding_scope'])
        self.assertNotIn('endpoint_binding', result)

    def test_old_explicit_snapshot_gets_api_url_from_same_live_epoch(self):
        info = evidence()
        del info['server_url']
        del info['evidence']['api_startup_line']
        with tempfile.TemporaryDirectory() as temp, \
                mock.patch.object(service_info, 'inspect_container', return_value=live()), \
                mock.patch.object(service_info, 'docker_logs', return_value=startup()) as logs:
            result = benchmark.load_service_info(HTTP(), self.write(temp, info))
        self.assertTrue(result['endpoint_binding']['verified'])
        logs.assert_called_once_with(live())


if __name__ == '__main__':
    unittest.main()
