#!/usr/bin/env python3
"""Collect bounded physical HBM counters during an all-request decode window.

Run only when the service owner schedules a hardware capture. This tool sends
real independent requests and invokes msprof in the existing container. It does
not restart a service, start a model or enable the torch profiler. All reported
throughput belongs to an instrumented request and is excluded from baseline TPS.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

try:
    from . import benchmark
except ImportError:
    import benchmark


class HBMTrigger:
    """Launch system counters only after every independent request is decoding."""
    def __init__(self, batch: int, after_tokens: int, seconds: int, directory: Path,
                 container: str, logical_devices: tuple[int, ...] = (0, 1)):
        deployment = Path(__file__).resolve().parent.parent
        relative = directory.resolve().relative_to(deployment)
        self.directory = directory
        self.container_directory = '/deployment/' + relative.as_posix()
        self.counts = [0] * batch
        self.after_tokens = after_tokens
        self.finished = set()
        self.closed = False
        self.condition = threading.Condition()
        self.seconds = seconds
        self.command = ['sudo', '-n', 'docker', 'exec', container, 'timeout',
                        '--signal=TERM', '--kill-after=5s', f'{seconds + 30}s', 'msprof',
                        '--output=' + self.container_directory + '/hardware',
                        '--sys-devices=' + ','.join(map(str, logical_devices)),
                        f'--sys-period={seconds}', '--sys-hardware-mem=on',
                        '--sys-hardware-mem-freq=100', '--llc-profiling=read']
        self.owner_command = ['sudo', '-n', 'docker', 'exec', container, 'chown', '-R',
                              f'{os.getuid()}:{os.getgid()}', self.container_directory + '/hardware']
        self.record = {'status': 'waiting_for_all_requests_decode', 'command': self.command,
                       'owner_command': self.owner_command,
                       'logical_devices': list(logical_devices), 'physical_devices_expected': [10, 11],
                       'mapping_scope': 'existing container logical 0/1 map to physical 10/11; confirm service identity separately',
                       'capture_seconds': seconds, 'torch_profiler_started': False,
                       'client_timing_is_instrumented': True}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def progress(self, index: int, count: int):
        with self.condition:
            self.counts[index] = count
            self.condition.notify_all()

    def request_finished(self, index: int):
        with self.condition:
            self.finished.add(index)
            self.condition.notify_all()

    def _run(self):
        try:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.finished or min(self.counts) >= self.after_tokens)
                if self.closed or self.finished:
                    self.record.update(status='not_started', error='a request ended before the all-request decode barrier')
                    return
                self.record['client_token_counts_at_launch'] = list(self.counts)
            self.record['collector_launch_wall_ns'] = time.time_ns()
            self.record['collector_launch_monotonic_ns'] = time.perf_counter_ns()
            with (self.directory / 'collector.log').open('w') as log:
                process = subprocess.Popen(self.command, stdout=log, stderr=subprocess.STDOUT)
                try:
                    code = process.wait(timeout=self.seconds + 45)
                except subprocess.TimeoutExpired:
                    # Killing docker exec's client does not reliably kill a
                    # container process. Preserve this uncertainty; do not
                    # claim the collector stopped or perform broad process kills.
                    process.terminate()
                    self.record.update(status='failed', error='collector client timed out; inspect collector.log and container process state',
                                       collector_may_still_be_running=True)
                    return
            self.record['collector_exit_code'] = code
            self.record['collector_end_wall_ns'] = time.time_ns()
            self.record['collector_end_monotonic_ns'] = time.perf_counter_ns()
            with self.condition:
                self.record['client_token_counts_at_collector_end'] = list(self.counts)
                self.record['requests_finished_by_collector_end'] = sorted(self.finished)
            if code:
                self.record.update(status='failed', error=f'msprof exited {code}; inspect collector.log')
                return
            ownership = subprocess.run(self.owner_command, capture_output=True, text=True, timeout=30)
            self.record['owner_exit_code'] = ownership.returncode
            if ownership.returncode:
                self.record.update(status='failed', error='could not expose collected files to host user',
                                   owner_error=ownership.stderr[-2000:])
                return
            self.record['status'] = 'complete'
        except Exception as exc:
            self.record.update(status='failed', error=f'{type(exc).__name__}: {exc}')

    def finish(self) -> dict:
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        # The normal full request outlives the 1--5 second sample. Polling/waits
        # are bounded below one minute so external supervisors remain responsive.
        self.thread.join(timeout=self.seconds + 46)
        if self.thread.is_alive():
            self.record.update(status='failed', error='hardware control thread did not finish',
                               collector_may_still_be_running=True)
        return self.record


def read_hbm_database(path: Path) -> dict[int, list[dict]]:
    """Same right-endpoint bytes/s interpretation as deployment/analyze_hbm.py.

    Read only the completed profiler database. AIC GM accesses are never passed
    here as physical HBM samples. Each sample must contain every observed HBM
    channel for both read and write counters; initial/final bins are trimmed.
    """
    connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        types = {value: identity for identity, value in connection.execute('SELECT id,value FROM STRING_IDS')
                 if value in ('read', 'write')}
        if set(types) != {'read', 'write'}:
            raise ValueError(f'HBM read/write type IDs not found: {types}')
        records = connection.execute('SELECT deviceId,timestampNs,bandwidth,hbmId,type FROM HBM').fetchall()
    finally:
        connection.close()
    by_device = defaultdict(list)
    for device, stamp, bandwidth, channel, kind in records:
        if kind not in types.values():
            continue
        rate = float(bandwidth)
        if rate < 0:
            raise ValueError('negative HBM byte rate')
        by_device[int(device)].append((int(stamp), rate, channel, kind))
    output = {}
    for device, device_rows in by_device.items():
        channels = {row[2] for row in device_rows}
        samples = defaultdict(lambda: {types['read']: {}, types['write']: {}})
        for stamp, rate, channel, kind in device_rows:
            if channel in samples[stamp][kind]:
                raise ValueError(f'duplicate HBM counter: device={device}, timestamp={stamp}, channel={channel}, type={kind}')
            samples[stamp][kind][channel] = rate
        complete = []
        for stamp, kinds in sorted(samples.items()):
            if any(set(kinds[kind]) != channels for kind in types.values()):
                continue
            complete.append({'timestamp_ns': stamp, 'read_Bps': sum(kinds[types['read']].values()),
                             'write_Bps': sum(kinds[types['write']].values()), 'channels': len(channels)})
        trimmed = complete[2:-2]
        if len(trimmed) < 10:
            raise ValueError(f'device {device}: fewer than 10 complete HBM samples after boundary trimming')
        output[device] = trimmed
    if set(output) != {0, 1}:
        raise ValueError(f'expected logical devices 0 and 1, got {sorted(output)}')
    return output


def completed_at_wall(row: dict, timestamp_ns: int) -> int:
    stream = row['token_events']
    times = [event['wall_ns'] for event in stream]
    index = bisect_right(times, timestamp_ns) - 1
    return stream[index]['cumulative_tokens'] if index >= 0 else 0


def _coherent_window_contiguous(samples: dict[int, list[dict]], requests: list[dict],
                    minimum_seconds: float = .5, minimum_steps: int = 8,
                    minimum_context: int | None = None, maximum_context: int | None = None) -> dict:
    """Find the longest HBM interval with equal actual token advances in every request.

    At both endpoints the vector count[i]-count[0] must match. Consequently
    every request advances the same exact number of streamed tokens, rather
    than dividing aggregate token counts by B and assuming a uniform batch.
    """
    if not requests or any(not row.get('token_events') for row in requests):
        raise ValueError('missing per-request token events')
    client_start = max(row['token_events'][0]['wall_ns'] for row in requests)
    client_end = min(row['token_events'][-1]['wall_ns'] for row in requests)
    lo = max(client_start, max(rows[0]['timestamp_ns'] for rows in samples.values()))
    hi = min(client_end, min(rows[-1]['timestamp_ns'] for rows in samples.values()))
    if hi <= lo:
        raise ValueError('physical HBM samples have no all-request decode overlap')
    candidates = sorted({row['timestamp_ns'] for rows in samples.values() for row in rows
                         if lo <= row['timestamp_ns'] <= hi})
    # Keep each pattern's first timestamp; any later matching pattern gives
    # equal per-request deltas. This is linear in candidate samples * batch.
    first_pattern = {}
    best = None
    timelines = [([event['wall_ns'] for event in row['token_events']],
                  [event['cumulative_tokens'] for event in row['token_events']]) for row in requests]
    for timestamp in candidates:
        indices = [bisect_right(times, timestamp) - 1 for times, _ in timelines]
        counts = [values[index] if index >= 0 else 0 for (_, values), index in zip(timelines, indices)]
        contexts = [row['usage']['prompt_tokens'] + count - 1 for row, count in zip(requests, counts)]
        if (minimum_context is not None and min(contexts) < minimum_context or
                maximum_context is not None and max(contexts) > maximum_context):
            continue
        pattern = tuple(count - counts[0] for count in counts)
        if pattern not in first_pattern:
            first_pattern[pattern] = (timestamp, counts)
            continue
        start, before = first_pattern[pattern]
        steps = counts[0] - before[0]
        seconds = (timestamp - start) / 1e9
        if steps < minimum_steps or seconds < minimum_seconds:
            continue
        if best is None or seconds > best['seconds']:
            deltas = [after - previous for after, previous in zip(counts, before)]
            if any(delta != steps for delta in deltas):
                raise AssertionError('endpoint pattern did not produce equal per-request token deltas')
            best = {'window_wall_ns': [start, timestamp], 'seconds': seconds,
                    'completed_decode_steps': steps,
                    'completed_tokens': steps * len(requests),
                    'per_request_token_counts_start': before, 'per_request_token_counts_end': counts,
                    'per_request_token_deltas': deltas,
                    'client_common_decode_window_wall_ns': [client_start, client_end],
                    'context_tokens_min': min(row['usage']['prompt_tokens'] + count - 1
                                              for row, count in zip(requests, before)),
                    'context_tokens_max': max(row['usage']['prompt_tokens'] + count - 1
                                              for row, count in zip(requests, counts))}
    if best is None:
        raise ValueError('no sufficiently long HBM interval with equal token advances across every request; '
                         'refuse aggregate-token/B step inference')
    return best



# Collection above is fixed at 100Hz. This is a sampling-quality policy,
# not an assumed hardware counter width or a correction for missing bytes.
HBM_MAXIMUM_SAMPLE_GAP_NS = 20_000_000


def hbm_sampling_quality(samples, maximum_gap_ns=HBM_MAXIMUM_SAMPLE_GAP_NS):
    import statistics
    evidence = {}
    gaps = []
    for device, rows in sorted(samples.items()):
        intervals = [b['timestamp_ns'] - a['timestamp_ns'] for a, b in zip(rows, rows[1:])]
        if any(interval <= 0 for interval in intervals):
            raise ValueError('HBM timestamps must be strictly increasing')
        bad = [{'start_ns': a['timestamp_ns'], 'end_ns': b['timestamp_ns'],
                'interval_ns': b['timestamp_ns'] - a['timestamp_ns']}
               for a, b in zip(rows, rows[1:])
               if b['timestamp_ns'] - a['timestamp_ns'] > maximum_gap_ns]
        evidence[str(device)] = {'complete_samples': len(rows),
                                 'median_interval_ns': statistics.median(intervals) if intervals else None,
                                 'maximum_interval_ns': max(intervals) if intervals else None,
                                 'excluded_gaps': bad}
        gaps.extend(bad)
    return {'configured_frequency_hz': 100, 'maximum_interval_ns': maximum_gap_ns,
            'policy': 'Do not integrate across intervals longer than two configured sample periods; '
                      'no interpolation, byte repair or counter-width assumption.',
            'devices': evidence}, gaps


def coherent_window(samples: dict[int, list[dict]], requests: list[dict],
                    minimum_seconds: float = .5, minimum_steps: int = 8,
                    minimum_context: int | None = None, maximum_context: int | None = None) -> dict:
    # Keep the original exact per-request endpoint and context selection.
    # Its tentative longest result is returned only if every intersected
    # device interval meets the explicit sampling-quality policy.
    original = _coherent_window_contiguous(samples, requests, minimum_seconds, minimum_steps,
                                           minimum_context, maximum_context)
    quality, gaps = hbm_sampling_quality(samples)
    lo, hi = original['window_wall_ns']
    relevant = sorted((g['start_ns'], g['end_ns']) for g in gaps
                      if g['start_ns'] < hi and g['end_ns'] > lo)
    if not relevant:
        original['sample_window_quality'] = {**quality, 'selected_interval_has_no_excluded_gap': True,
                                              'legacy_window_unchanged': True}
        return original
    # A different request-progress pattern can win after splitting. Search
    # the whole client/sample overlap, not only the old winning pattern.
    lo = max(max(row['token_events'][0]['wall_ns'] for row in requests),
             max(rows[0]['timestamp_ns'] for rows in samples.values()))
    hi = min(min(row['token_events'][-1]['wall_ns'] for row in requests),
             min(rows[-1]['timestamp_ns'] for rows in samples.values()))
    relevant = sorted((g['start_ns'], g['end_ns']) for g in gaps
                      if g['start_ns'] < hi and g['end_ns'] > lo)
    ranges = []
    cursor = lo
    for start, end in relevant:
        start, end = max(lo, start), min(hi, end)
        if start > cursor:
            ranges.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < hi:
        ranges.append((cursor, hi))
    best = None
    for start, end in ranges:
        # Retain each device's bracketing samples, needed for the same
        # right-endpoint integral at asynchronous device boundaries.
        subset = {}
        for device, rows in samples.items():
            stamps = [row['timestamp_ns'] for row in rows]
            first = max(0, bisect_right(stamps, start) - 1)
            last = bisect_right(stamps, end)
            if last < len(stamps) and stamps[last - 1] != end:
                last += 1
            subset[device] = rows[first:last]
        if any(len(rows) < 2 for rows in subset.values()):
            continue
        try:
            result = _coherent_window_contiguous(subset, requests, minimum_seconds, minimum_steps,
                                                 minimum_context, maximum_context)
        except ValueError:
            continue
        begin, finish = result['window_wall_ns']
        if begin < start or finish > end:
            raise AssertionError('continuous sample interval escaped the valid range')
        if best is None or result['seconds'] > best['seconds']:
            best = result
    if best is None:
        raise ValueError('no sufficiently long continuous HBM interval with complete samples and equal '
                         'per-request advances; refuse integration across sampling gaps')
    best['sample_window_quality'] = {**quality, 'selected_interval_has_no_excluded_gap': True,
                                     'legacy_window_unchanged': False,
                                     'legacy_window_wall_ns': original['window_wall_ns']}
    return best


def integrate_hbm(rows: list[dict], lo: int, hi: int) -> dict:
    if hi <= lo or lo < rows[0]['timestamp_ns'] or hi > rows[-1]['timestamp_ns']:
        raise ValueError('HBM integration window lies outside complete samples')
    read_bytes = write_bytes = 0.
    bins = 0
    for previous, current in zip(rows, rows[1:]):
        start = max(lo, previous['timestamp_ns'])
        end = min(hi, current['timestamp_ns'])
        if end <= start:
            continue
        seconds = (end - start) / 1e9
        read_bytes += current['read_Bps'] * seconds
        write_bytes += current['write_Bps'] * seconds
        bins += 1
    return {'read_bytes': read_bytes, 'write_bytes': write_bytes, 'integrated_bins': bins,
            'channels': rows[0]['channels']}


def summarize(directory: Path, case: dict, minimum_seconds=.5, minimum_steps=8) -> dict:
    paths = sorted((directory / 'hardware').rglob('msprof_*.db'))
    if len(paths) != 1:
        raise ValueError(f'expected one msprof DB under {directory}/hardware, found {len(paths)}')
    database = paths[0]
    samples = read_hbm_database(database)
    window = coherent_window(samples, case['requests'], minimum_seconds, minimum_steps,
                             minimum_context=4096, maximum_context=4608)
    expected_input = case['input_tokens_per_request']
    # Do not silently use later 8K data against the 4K arithmetic-intensity target.
    near = (expected_input == 4096 and window['context_tokens_min'] >= 4096 and window['context_tokens_max'] <= 4608)
    lo, hi = window['window_wall_ns']
    ranks = []
    for device, rows in sorted(samples.items()):
        count = integrate_hbm(rows, lo, hi)
        count.update(rank=device, logical_device=device,
                     read_write_bytes_per_decode_step=(count['read_bytes'] + count['write_bytes']) /
                                                       window['completed_decode_steps'],
                     read_write_bytes_per_output_token=(count['read_bytes'] + count['write_bytes']) /
                                                        window['completed_tokens'])
        ranks.append(count)
    return {'schema_version': 1, 'status': 'complete' if near else 'outside_near_4k_reference',
            'physical_hbm': True, 'actual_batch_size': case['requested_batch_size'],
            'expected_padded_capture_size': benchmark.capture_bucket(case['requested_batch_size'], benchmark.DEFAULT_BATCHES),
            'runtime_dispatch_verified': False, 'eligible_for_near_4k_reference': near,
            **window, 'ranks': ranks,
            'provenance': {'database': str(database), 'database_sha256': hashlib.sha256(database.read_bytes()).hexdigest(),
                           'hardware_table': 'CANN system HBM; STRING_IDS read/write; all observed channels',
                           'collector': case.get('hardware'),
                           'integration': 'right-endpoint byte-rate integral, complete channels, trim 2 boundary samples per device',
                           'counter_interpretation': 'bandwidth treated as bytes/s, matching deployment/analyze_hbm.py'},
            'step_count_scope': 'equal per-request streamed-token advances at both HBM endpoints, MTP off; exact observed '
                                'token counts, not a reconstruction from aggregate throughput or a speculative acceptance factor',
            'timing_limits': ['client arrival times lag device completion; HBM endpoints need not be the same phase within a device step',
                              'boundary work can contribute a partial step at either endpoint; report this sampling uncertainty',
                              'native runtime dispatch evidence is still required to prove every timed device step used the intended batch',
                              'client throughput in this capture is instrumented and is not the production baseline'],
            'conservative_boundary_uncertainty_steps': 2,
            'conservative_relative_boundary_uncertainty': 2 / window['completed_decode_steps']}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    p.add_argument('--model', default=benchmark.DEFAULT_MODEL)
    p.add_argument('--service-config-evidence', type=Path)
    p.add_argument('--batch-sizes', type=benchmark.sizes, default=list(benchmark.DEFAULT_BATCHES))
    p.add_argument('--capture-sizes', type=benchmark.sizes, default=list(benchmark.DEFAULT_BATCHES))
    p.add_argument('--input-tokens', type=benchmark.positive, default=4096)
    p.add_argument('--output-tokens', type=benchmark.positive, default=4096)
    p.add_argument('--after-tokens', type=benchmark.positive, default=32)
    p.add_argument('--seconds', type=int, choices=range(1, 6), default=2)
    p.add_argument('--container', default='qwen4-bf16-tp2')
    p.add_argument('--seed', type=int, default=20261211)
    p.add_argument('--timeout', type=benchmark.positive, default=7200)
    p.add_argument('--prompt-manifest', type=Path, help='reuse the distinct exact prompts from a prior batch benchmark')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--analyze-only', type=Path, help='existing hardware case directory containing client-results.json and hardware/; no requests or commands')
    p.add_argument('--plan', action='store_true', help='print plan without HTTP, subprocess or device operations')
    a = p.parse_args(argv)
    if a.analyze_only:
        case = json.loads((a.analyze_only / 'client-results.json').read_text())
        result = summarize(a.analyze_only, case)
        (a.analyze_only / 'hbm-summary.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0 if result['eligible_for_near_4k_reference'] else 1
    if a.output_tokens < 512 or a.output_tokens <= a.after_tokens:
        p.error('HBM capture needs >=512 output tokens per request; default 4096 honors the full-request policy')
    if a.capture_sizes != list(benchmark.DEFAULT_BATCHES):
        p.error('this hardware tool currently requires capture sizes 2,4,8,16,24,32,48,64')
    if a.plan:
        print(json.dumps({'batch_sizes': a.batch_sizes, 'input_tokens_per_request': a.input_tokens,
                          'output_tokens_per_request': a.output_tokens, 'after_all_requests_reach_tokens': a.after_tokens,
                          'seconds': a.seconds, 'logical_devices': [0, 1], 'physical_devices_expected': [10, 11],
                          'collector': 'msprof system HBM/LLC, separate from torch profiler and throughput baseline',
                          'normal_execution_sends_real_requests': True, 'plan_executed_requests_or_commands': False}, indent=2))
        return 0
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    root = a.output_dir or Path(__file__).resolve().parent / 'results' / ('hbm-' + stamp)
    deployment = Path(__file__).resolve().parent.parent
    try:
        root.resolve().relative_to(deployment)
    except ValueError:
        p.error('--output-dir must be under deployment/ so the existing container mount can expose hardware files')
    root.mkdir(parents=True, exist_ok=False)
    http = benchmark.HTTP(a.base_url, a.timeout)
    record = {'schema_version': 1, 'run_id': stamp, 'kind': 'hardware_profiled_only',
              'status': 'running', 'options': {key: str(value) if isinstance(value, Path) else value for key, value in vars(a).items()},
              'runs': [], 'client_throughput_excluded_from_baseline': True}

    def save():
        (root / 'client-results.json').write_text(json.dumps(record, indent=2))

    save()
    try:
        info = benchmark.load_service_info(http, a.service_config_evidence)
        record['service_info'] = info
        record['service_contract'] = benchmark.service_contract(info, a.batch_sizes, a.capture_sizes,
                                                                a.input_tokens, a.output_tokens)
        metrics = http.text('/metrics')
        (root / 'metrics-before.txt').write_text(metrics)
        if any(value > 0 for key, value in benchmark.prometheus_selected(metrics).items()
               if 'num_requests_running' in key or 'num_requests_waiting' in key):
            raise ValueError('service is not idle before the controlled hardware load')
        if a.prompt_manifest:
            prompts = json.loads(a.prompt_manifest.read_text())['prompts']
        else:
            prompts = []
            for index in range(max(a.batch_sizes)):
                tokenized = http.json('/tokenize', {'model': a.model,
                    'prompt': benchmark.prompt_text(a.seed, index, a.input_tokens), 'add_special_tokens': False})
                prompts.append(tokenized['tokens'][:a.input_tokens])
        if len(prompts) < max(a.batch_sizes) or any(len(ids) != a.input_tokens for ids in prompts):
            raise ValueError('prompt manifest has insufficient or incorrect-length prompt IDs')
        if len({tuple(ids) for ids in prompts[:max(a.batch_sizes)]}) != max(a.batch_sizes):
            raise ValueError('duplicate prompts would bias expert/weight reuse')
        record['prompts'] = prompts[:max(a.batch_sizes)]
        record['plan'] = {'capture_sizes': a.capture_sizes, 'batch_sizes': a.batch_sizes}
        save()
        for batch in a.batch_sizes:
            directory = root / f'b{batch}'
            directory.mkdir()
            trigger = HBMTrigger(batch, a.after_tokens, a.seconds, directory, a.container)
            key = f'batchhbm-{stamp}-b{batch}'
            print(f'HBM batch={batch}: {a.input_tokens}+{a.output_tokens}, all-request barrier={a.after_tokens}', flush=True)
            case = benchmark.run_batch(http, prompts[:batch], a.model, a.output_tokens, key,
                                       a.input_tokens, a.after_tokens, 128, external_trigger=trigger)
            case.update(phase='hardware_profiled', client_timing_is_instrumented=True,
                        expected_padded_capture_size=benchmark.capture_bucket(batch, a.capture_sizes))
            (directory / 'client-results.json').write_text(json.dumps(case, indent=2))
            record['runs'].append(case)
            save()
            if case['status'] != 'complete' or case['hardware']['status'] != 'complete':
                raise ValueError(f'HBM request/collector failed for batch {batch}; see saved artifacts')
            measured = summarize(directory, case)
            (directory / 'hbm-summary.json').write_text(json.dumps(measured, indent=2))
            case['hbm_summary_file'] = str(directory / 'hbm-summary.json')
            case['hbm_reference_window_eligible'] = measured['eligible_for_near_4k_reference']
            save()
            print(json.dumps({'batch': batch, 'context_tokens': [measured['context_tokens_min'], measured['context_tokens_max']],
                              'completed_steps': measured['completed_decode_steps'], 'near_4k_eligible': measured['eligible_for_near_4k_reference'],
                              'rank_bytes_per_step': [row['read_write_bytes_per_decode_step'] for row in measured['ranks']],
                              'throughput_is_instrumented': True}), flush=True)
            if not measured['eligible_for_near_4k_reference']:
                raise ValueError('hardware window is outside the near-4K reference; no AI acceptance claim')
        (root / 'metrics-after.txt').write_text(http.text('/metrics'))
        record['status'] = 'complete'
        save()
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        save()
        print(f'{record["error"]}; artifacts: {root}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
