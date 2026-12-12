"""CPU fixtures for physical-HBM integration and exact per-request step matching."""
import io
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

from deployment.batch_decode import hardware


def samples():
    return {device: [{'timestamp_ns': index * 10_000_000 + device * 1_000_000,
                      'read_Bps': 100., 'write_Bps': 20., 'channels': 2} for index in range(40)]
            for device in (0, 1)}


def request(index, lead=0, shift=0):
    return {'usage': {'prompt_tokens': 4096},
            'token_events': [{'wall_ns': tick * 10_000_000 + shift,
                              'cumulative_tokens': tick + lead} for tick in range(1, 41)]}


class HardwareTests(unittest.TestCase):
    def test_exact_all_request_token_deltas(self):
        result = hardware.coherent_window(samples(), [request(0, 3), request(1, 0, 1_000_000)], .05, 8)
        self.assertEqual(result['per_request_token_deltas'], [result['completed_decode_steps']] * 2)
        self.assertEqual(result['completed_tokens'], result['completed_decode_steps'] * 2)
        self.assertGreater(result['completed_decode_steps'], 30)
        self.assertGreaterEqual(result['window_wall_ns'][0], result['client_common_decode_window_wall_ns'][0])
        self.assertLessEqual(result['window_wall_ns'][1], result['client_common_decode_window_wall_ns'][1])

    def test_ragged_requests_are_rejected(self):
        rows = [request(0), request(1)]
        rows[0]['token_events'] = rows[0]['token_events'][:10]
        rows[1]['token_events'] = rows[1]['token_events'][20:]
        with self.assertRaisesRegex(ValueError, 'no all-request decode overlap'):
            hardware.coherent_window(samples(), rows)

    def test_context_limit_clips_instead_of_silently_using_later_context(self):
        result = hardware.coherent_window(samples(), [request(0), request(1)], .05, 8,
                                          minimum_context=4096, maximum_context=4115)
        self.assertLessEqual(result['context_tokens_max'], 4115)
        with self.assertRaisesRegex(ValueError, 'no sufficiently long'):
            hardware.coherent_window(samples(), [request(0), request(1)], .05, 8,
                                     minimum_context=4096, maximum_context=4097)

    def test_right_endpoint_integral_with_fractional_boundary_bins(self):
        rows = [{'timestamp_ns': i * 100_000_000, 'read_Bps': 100. + i,
                 'write_Bps': 20., 'channels': 2} for i in range(11)]
        result = hardware.integrate_hbm(rows, 250_000_000, 800_000_000)
        expected_read = 103 * .05 + sum((100 + i) * .1 for i in range(4, 9))
        self.assertAlmostEqual(result['read_bytes'], expected_read)
        self.assertAlmostEqual(result['write_bytes'], 11.)
        self.assertEqual(result['integrated_bins'], 6)

    def test_database_requires_complete_physical_channels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'msprof_cpu_fixture.db'
            db = sqlite3.connect(path)
            db.executescript('CREATE TABLE STRING_IDS(id INTEGER,value TEXT);'
                             'INSERT INTO STRING_IDS VALUES(1,"read"),(2,"write");'
                             'CREATE TABLE HBM(deviceId INTEGER,timestampNs INTEGER,bandwidth REAL,hbmId INTEGER,type INTEGER);')
            for device in (0, 1):
                for index in range(24):
                    for channel in (0, 1):
                        for kind, rate in ((1, 100.), (2, 20.)):
                            if device == 0 and index == 2 and channel == 1 and kind == 2:
                                continue
                            db.execute('INSERT INTO HBM VALUES(?,?,?,?,?)',
                                       (device, index * 10_000_000, rate, channel, kind))
            db.commit()
            db.close()
            result = hardware.read_hbm_database(path)
        self.assertEqual(len(result[0]), 19)
        self.assertEqual(len(result[1]), 20)
        self.assertEqual(result[0][0]['read_Bps'], 200.)
        self.assertEqual(result[0][0]['write_Bps'], 40.)
        self.assertEqual(result[0][0]['channels'], 2)

    def test_plan_and_failed_barrier_never_execute_subprocess(self):
        with mock.patch.object(hardware.subprocess, 'Popen', side_effect=AssertionError('NPU command used')) as popen, \
             mock.patch.object(hardware.subprocess, 'run', side_effect=AssertionError('command used')), \
             mock.patch.object(hardware.benchmark.HTTP, 'open', side_effect=AssertionError('HTTP used')), \
             mock.patch('sys.stdout', new_callable=io.StringIO):
            self.assertEqual(hardware.main(['--plan', '--batch-sizes', '2,64']), 0)
            directory = Path(hardware.__file__).resolve().parent / 'not-created-cpu-fixture'
            trigger = hardware.HBMTrigger(2, 32, 2, directory, 'unused')
            trigger.progress(0, 4096)
            trigger.request_finished(0)
            trigger.progress(1, 32)
            self.assertEqual(trigger.finish()['status'], 'not_started')
            popen.assert_not_called()


if __name__ == '__main__':
    unittest.main()
