#!/usr/bin/env python3
"""Measure distinct concurrent requests on an already running MTP-off service.

This program never launches/restarts a model or runs a device-side command.
--plan performs no HTTP requests. Normal execution sends real requests.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

DEFAULT_BATCHES = (1, 2, 4, 8, 16, 24, 32, 48, 64)
DEFAULT_MODEL = 'Qwen4-35B-A3B-Uncensored'
METRICS = ('AiCoreNone', 'MemoryAccess', 'ArithmeticUtilization', 'PipeUtilization',
           'Memory', 'MemoryL0', 'MemoryUB', 'ResourceConflictRatio', 'L2Cache')


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return number


def sizes(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected comma-separated positive integers') from exc
    if not result or any(item < 1 or item > 64 for item in result):
        raise argparse.ArgumentTypeError('batch/capture sizes must be within 1..64')
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError('sizes must be unique')
    return sorted(result)


def capture_bucket(actual: int, captures: list[int] | tuple[int, ...]) -> int | None:
    """An expectation only: runtime evidence must separately confirm dispatch."""
    return next((item for item in sorted(captures) if item >= actual), None)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo = int(position)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summary(values: list[float]) -> dict:
    if not values:
        return {'count': 0, 'mean': None, 'median': None, 'p90': None, 'min': None, 'max': None}
    return {'count': len(values), 'mean': statistics.mean(values),
            'median': statistics.median(values), 'p90': percentile(values, .9),
            'min': min(values), 'max': max(values)}


def prompt_text(seed: int, index: int, input_tokens: int) -> str:
    """Distinct deterministic documents, without repeated filler paragraphs.

    Numbers and clause selection vary on every line; request identity is at the
    beginning, before any potentially shared token prefix could become a block.
    Generation remains a real teacher workload rather than duplicated token IDs.
    """
    rng = random.Random(f'qwen4-batch-decode-v1:{seed}:{index}')
    systems = ('cooling loop', 'power converter', 'optical link', 'storage array',
               'robot actuator', 'sensor bus', 'control board', 'clock network')
    actions = ('inspect', 'rebalance', 'calibrate', 'isolate', 'replace', 'sample',
               'characterize', 'validate', 'measure', 'compare')
    signals = ('temperature', 'voltage', 'phase', 'pressure', 'latency', 'current',
               'frequency', 'throughput', 'error rate', 'jitter')
    identity = hashlib.sha256(f'{seed}:{index}'.encode()).hexdigest()[:24]
    lines = [f'Document {identity}; independent engineering record {index}.',
             'Read all numbered observations and explain the likely causes, tradeoffs, '
             'and next experiments. Give a detailed analysis using the actual evidence.']
    # Deliberately overproduce before tokenization; the exact IDs are sliced once.
    for line in range(max(64, input_tokens // 6)):
        sample = rng.randrange(1000000, 1000000000)
        lines.append(f'{index:03d}/{line:06d} sample {sample}: {rng.choice(systems)} '
                     f'{rng.choice(signals)}={rng.randrange(17, 99991) / 37:.5f}; '
                     f'{rng.choice(actions)} channel {rng.randrange(1, 4097)}, '
                     f'limit {rng.randrange(1, 65536)}, residual {rng.randrange(-9999, 9999)}; '
                     f'compare revision {rng.randrange(10000, 100000)}.')
    return '\n'.join(lines)


class HTTPStatusError(RuntimeError):
    def __init__(self, path: str, status: int, body: str):
        super().__init__(f'{path}: HTTP {status}: {body}')
        self.status_code = status


class HTTP:
    def __init__(self, base: str, timeout: float):
        self.base = base.rstrip('/')
        self.timeout = timeout
        self.local = threading.local()

    def open(self, path: str, data=None):
        if not hasattr(self.local, 'opener'):
            self.local.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(self.base + path,
                                         data=None if data is None else json.dumps(data).encode(),
                                         headers={'Content-Type': 'application/json'})
        try:
            return self.local.opener.open(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            raise HTTPStatusError(path, exc.code, exc.read().decode(errors='replace')) from exc

    def json(self, path: str, data=None):
        with self.open(path, data) as response:
            body = response.read()
            return json.loads(body) if body.strip() else {'http_status': response.status}

    def text(self, path: str) -> str:
        with self.open(path) as response:
            return response.read().decode()


def service_contract(info: dict, batches: list[int], captures: list[int],
                     input_tokens: int, output_tokens: int) -> dict:
    config = info.get('vllm_config')
    if not isinstance(config, dict):
        raise ValueError('/server_info?config_format=json must provide structured vllm_config')
    # Fail closed. A missing field does not establish that speculation is off.
    if 'speculative_config' not in config:
        raise ValueError('server_info has no speculative_config; cannot verify MTP is off')
    if config['speculative_config'] is not None:
        raise ValueError('this measurement requires speculative_config=null (MTP disabled)')
    scheduler = config.get('scheduler_config') or {}
    max_seqs = scheduler.get('max_num_seqs')
    if not isinstance(max_seqs, int) or max_seqs < max(batches):
        raise ValueError(f'max_num_seqs={max_seqs} cannot hold requested batch {max(batches)}')
    model = config.get('model_config') or {}
    max_len = model.get('max_model_len')
    if not isinstance(max_len, int) or max_len < input_tokens + output_tokens:
        raise ValueError(f'max_model_len={max_len} is below input+output length')
    compilation = config.get('compilation_config') or {}
    observed_captures = compilation.get('decode_cudagraph_capture_request_sizes')
    if not isinstance(observed_captures, list) or sorted(observed_captures) != sorted(captures):
        raise ValueError(f'capture request sizes {observed_captures!r} differ from expected {captures}')
    raw_mode = compilation.get('cudagraph_mode', '')
    mode = str(raw_mode)
    full_decode = ('FULL' in mode or raw_mode == 2 or
                   isinstance(raw_mode, (list, tuple)) and raw_mode and raw_mode[0] == 2)
    if not full_decode:
        raise ValueError(f'expected full decode graphs, got cudagraph_mode={mode!r}')
    return {'mtp_enabled': False, 'num_tokens_per_request_per_decode_step': 1,
            'max_num_seqs': max_seqs, 'max_model_len': max_len,
            'configured_capture_request_sizes': observed_captures,
            'configured_graph_mode': mode,
            'padding_rule': 'smallest configured capture bucket >= actual request count; '
                            'expected only until runtime dispatch evidence is supplied',
            'expected_capture_buckets': {str(batch): capture_bucket(batch, captures) for batch in batches}}



def validate_config_evidence(info: dict, live: dict) -> dict:
    """Verify a documented startup snapshot belongs to the currently running container."""
    for key in ('container_id', 'started_at'):
        if not info.get(key) or info[key] != live.get(key):
            raise ValueError(f'stale service-config evidence: {key} differs from live Docker identity')
    if live.get('running') is not True:
        raise ValueError('evidence container is not running')
    if type(info.get('pid')) is not int or info['pid'] <= 0 or info['pid'] != live.get('pid'):
        raise ValueError('stale service-config evidence: live container PID missing or differs')
    if not info.get('origin') or not isinstance(info.get('vllm_config'), dict):
        raise ValueError('service-config evidence requires explicit origin and structured vllm_config')
    proof = info.get('evidence') or {}
    engine = proof.get('engine_config_line', '')
    startup = proof.get('startup_args_line', '')
    if 'speculative_config=None' not in engine or proof.get('startup_graphs_complete') is not True:
        raise ValueError('evidence must document actual EngineCore speculation=None and completed graph capture')
    seqs = re.search(r"['\"]max_num_seqs['\"]\s*:\s*(\d+)", startup)
    length = re.search(r'max_seq_len\s*=\s*(\d+)', engine)
    captures = re.search(r"['\"]decode_cudagraph_capture_request_sizes['\"]\s*:\s*(\[[^\]]*\])", engine)
    config = info['vllm_config']
    if not seqs or int(seqs.group(1)) != (config.get('scheduler_config') or {}).get('max_num_seqs'):
        raise ValueError('max_num_seqs summary differs from actual startup args')
    if not length or int(length.group(1)) != (config.get('model_config') or {}).get('max_model_len'):
        raise ValueError('max_model_len summary differs from actual EngineCore config')
    if not captures or json.loads(captures.group(1)) != (config.get('compilation_config') or {}).get('decode_cudagraph_capture_request_sizes'):
        raise ValueError('capture-size summary differs from actual EngineCore config')
    if 'CUDAGraphMode.FULL_DECODE_ONLY' not in engine:
        raise ValueError('actual EngineCore config does not establish full decode graphs')
    return {**info, 'runtime_identity_verified': live,
            'config_source': 'explicit startup/Docker evidence, not /server_info HTTP',
            'source_validation': 'live container ID, StartedAt, PID, running state and actual startup fields matched'}


def load_service_info(http: HTTP, evidence_path: Path | None, *, evidence_dir: Path | None = None,
                      container: str = 'qwen4-bf16-tp2', model: str = DEFAULT_MODEL) -> dict:
    try:
        from . import service_info
    except ImportError:
        import service_info
    return service_info.load(http, evidence_path, validate_config_evidence,
                             evidence_dir=evidence_dir, container=container, model=model)


def sse_payloads(response):
    """Parse SSE event framing, including multi-line data fields and errors."""
    pieces = []
    done = False
    for raw in response:
        line = raw.decode('utf-8').rstrip('\r\n') if isinstance(raw, bytes) else raw.rstrip('\r\n')
        if line.startswith(':'):
            continue
        if not line:
            if not pieces:
                continue
            text = '\n'.join(pieces)
            pieces = []
            if text == '[DONE]':
                done = True
                yield None
                break
            value = json.loads(text)
            if value.get('error'):
                raise ValueError(f'stream error: {value["error"]}')
            yield value
        elif line.startswith('data:'):
            pieces.append(line[5:].lstrip(' '))
    if not done:
        raise ValueError('incomplete SSE stream: missing [DONE]')


def token_count_at(events: list[dict], timestamp_ns: int) -> int:
    times = [event['monotonic_ns'] for event in events]
    index = bisect_right(times, timestamp_ns) - 1
    return events[index]['cumulative_tokens'] if index >= 0 else 0


def token_time(events: list[dict], count: int) -> int | None:
    return next((event['monotonic_ns'] for event in events
                 if event['cumulative_tokens'] >= count), None)


def request_summary(row: dict) -> dict:
    events = row['token_events']
    if not events:
        raise ValueError('no streamed token IDs')
    first, last = events[0], events[-1]
    # Coalesced first chunks have no individual token timestamps. Exclude all
    # their tokens, rather than inventing an earlier first-token time.
    decode_tokens = row['received_tokens'] - first['token_count']
    decode_s = (last['monotonic_ns'] - first['monotonic_ns']) / 1e9
    intervals = [(right['monotonic_ns'] - left['monotonic_ns']) / 1e6 / right['token_count']
                 for left, right in zip(events, events[1:])]
    return {'request_index': row['request_index'], 'request_id': row['request_id'],
            'ttft_s': (first['monotonic_ns'] - row['request_start_monotonic_ns']) / 1e9,
            'decode_s': decode_s, 'decode_tokens': decode_tokens,
            'decode_tokens_per_s': decode_tokens / decode_s if decode_s > 0 else None,
            'client_ms_per_decode_token': decode_s * 1000 / decode_tokens if decode_tokens > 0 else None,
            'stream_event_ms_per_token': summary(intervals),
            'first_event_tokens': first['token_count'],
            'coalesced_stream_events': sum(event['token_count'] > 1 for event in events),
            'prompt_tokens': row['usage']['prompt_tokens'],
            'completion_tokens': row['usage']['completion_tokens']}


def common_decode_window(rows: list[dict], input_tokens: int, skip_tokens: int,
                         window_tokens: int | None = None) -> dict:
    """A client-observed interval with every request already decoding.

    This establishes simultaneous clients, not scheduler batch shape. Token
    timestamps are SSE arrival times; runtime rows are needed for acceptance.
    """
    if not rows or any(not row.get('token_events') for row in rows):
        return {'valid': False, 'reason': 'one or more requests have no token events'}
    threshold = max(1, skip_tokens)
    starts = [token_time(row['token_events'], threshold) for row in rows]
    if any(value is None for value in starts):
        return {'valid': False, 'reason': 'one or more requests did not reach the window start threshold'}
    lo = max(starts)
    hi = min(row['token_events'][-1]['monotonic_ns'] for row in rows)
    counts_at_lo = [token_count_at(row['token_events'], lo) for row in rows]
    if window_tokens is not None:
        ends = [token_time(row['token_events'], count + window_tokens)
                for row, count in zip(rows, counts_at_lo)]
        if all(value is not None for value in ends):
            hi = min(hi, min(ends))
    if hi <= lo:
        return {'valid': False, 'reason': 'requests never shared a decode interval; prefill/finish was ragged',
                'start_monotonic_ns': lo, 'end_monotonic_ns': hi}
    seconds = (hi - lo) / 1e9
    per_request = []
    for row, before in zip(rows, counts_at_lo):
        after = token_count_at(row['token_events'], hi)
        count = after - before
        per_request.append({'request_index': row['request_index'],
                            'received_tokens_at_start': before, 'received_tokens_at_end': after,
                            'decode_tokens': count, 'decode_tokens_per_s': count / seconds,
                            'context_tokens_at_start': input_tokens + before - 1,
                            'context_tokens_at_end': input_tokens + after - 1})
    # Wall timestamps are sampled next to monotonic timestamps for alignment to
    # profiler/HBM clocks. Preserve both endpoints and the estimated mapping.
    anchor = rows[0]['token_events'][0]
    offset = anchor['wall_ns'] - anchor['monotonic_ns']
    total = sum(item['decode_tokens'] for item in per_request)
    return {'valid': total > 0 and all(item['decode_tokens'] > 0 for item in per_request),
            'scope': 'client arrival times; simultaneous decoding does not prove scheduler batch size',
            'start_monotonic_ns': lo, 'end_monotonic_ns': hi,
            'window_wall_ns_approx': [lo + offset, hi + offset], 'seconds': seconds,
            'client_concurrent_requests': len(rows), 'decode_tokens': total,
            'aggregate_decode_tokens_per_s': total / seconds,
            'mean_per_request_decode_tokens_per_s': total / seconds / len(rows),
            'context_tokens_min': min(item['context_tokens_at_start'] for item in per_request),
            'context_tokens_max': max(item['context_tokens_at_end'] for item in per_request),
            'per_request': per_request}


def prometheus_selected(text: str) -> dict:
    selected = ('num_requests_running', 'num_requests_waiting', 'num_preemptions_total',
                'spec_decode_num_drafts_total', 'spec_decode_num_draft_tokens_total',
                'spec_decode_num_accepted_tokens_total', 'generation_tokens_total',
                'prompt_tokens_total')
    values = {}
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        name, _, tail = line.partition(' ')
        if not any(name.split('{', 1)[0].endswith(suffix) for suffix in selected):
            continue
        try:
            values[name] = float(tail.split()[0])
        except (ValueError, IndexError):
            continue
    return values


class ProfileTrigger:
    def __init__(self, http: HTTP, batch: int, options: dict):
        self.http, self.batch, self.options = http, batch, options
        self.counts = [0] * batch
        self.condition = threading.Condition()
        self.closed = False
        self.finished_requests = set()
        self.record = {'requested': True, 'status': 'waiting_for_all_requests_decode',
                       'start_options': options}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def progress(self, index: int, count: int):
        with self.condition:
            self.counts[index] = count
            self.condition.notify_all()

    def request_finished(self, index: int):
        with self.condition:
            self.finished_requests.add(index)
            self.condition.notify_all()

    def _run(self):
        try:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.finished_requests or
                                        min(self.counts) >= self.options['trigger_after_tokens'])
                if self.closed or self.finished_requests:
                    self.record.update(status='not_started', error='no shared decode window before requests finished')
                    return
                self.record['client_token_counts_at_trigger'] = list(self.counts)
                remaining = self.options['output_tokens'] - max(self.counts)
                required = self.options['delay_iterations'] + self.options['max_iterations'] + 4
                if remaining < required:
                    self.record.update(status='not_started', error='insufficient shared decode tokens remain for full-batch capture')
                    return
            payload = {key: value for key, value in self.options.items()
                       if key not in ('trigger_after_tokens', 'output_tokens')}
            self.record['start_call_wall_ns'] = time.time_ns()
            self.record['start_response'] = self.http.json('/start_profile', payload)
            self.record.update(status='started', start_return_wall_ns=time.time_ns())
        except Exception as exc:
            self.record.update(status='failed', error=str(exc))

    def finish(self) -> dict:
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join(timeout=self.http.timeout + 1)
        if self.thread.is_alive():
            self.record.update(status='failed', error='profile control did not finish within HTTP timeout')
        if self.record['status'] == 'started':
            try:
                self.record['stop_call_wall_ns'] = time.time_ns()
                self.record['stop_response'] = self.http.json('/stop_profile', {})
                self.record.update(status='stopped', stop_return_wall_ns=time.time_ns())
            except Exception as exc:
                self.record.update(status='failed', error=str(exc))
        return self.record


def run_batch(http: HTTP, prompts: list[list[int]], model: str, output_tokens: int,
              key: str, input_tokens: int, skip_tokens: int, window_tokens: int,
              profile_options: dict | None = None, external_trigger=None) -> dict:
    batch = len(prompts)
    if profile_options and external_trigger is not None:
        raise ValueError('torch profiling and an external collector must run separately')
    barrier = threading.Barrier(batch + 1)
    trigger = ProfileTrigger(http, batch, profile_options) if profile_options else external_trigger
    case = {'key': key, 'requested_batch_size': batch, 'output_tokens': output_tokens,
            'input_tokens_per_request': input_tokens, 'status': 'running', 'requests': [],
            'observed_padded_capture_size': None, 'runtime_dispatch_verified': False,
            'num_tokens_per_request_per_decode_step': 1}

    def one(index: int):
        request_id = f'{key}-i{index:02d}'
        payload = {'model': model, 'prompt': prompts[index], 'request_id': request_id,
                   'add_special_tokens': False, 'min_tokens': output_tokens, 'max_tokens': output_tokens,
                   'ignore_eos': True, 'temperature': 0, 'n': 1, 'stream': True,
                   'stream_options': {'include_usage': True}, 'return_token_ids': True,
                   'cache_salt': uuid.uuid4().hex}
        row = {'request_index': index, 'request_id': request_id, 'cache_salt': payload['cache_salt'],
               'prompt_sha256': hashlib.sha256(json.dumps(prompts[index]).encode()).hexdigest(),
               'token_events': [], 'output_token_ids': [], 'received_tokens': 0, 'usage': None}
        barrier.wait()
        row['request_start_monotonic_ns'] = time.perf_counter_ns()
        row['request_start_wall_ns'] = time.time_ns()
        try:
            with http.open('/v1/completions', payload) as response:
                for chunk in sse_payloads(response):
                    if chunk is None:
                        break
                    if chunk.get('usage'):
                        row['usage'] = chunk['usage']
                    if chunk.get('metrics'):
                        row['response_metrics'] = chunk['metrics']
                    for choice in chunk.get('choices', []):
                        if choice.get('index', 0) != 0:
                            raise ValueError('expected n=1 for every independent HTTP request')
                        prompt_echo = choice.get('prompt_token_ids')
                        if prompt_echo is not None and prompt_echo != prompts[index]:
                            raise ValueError('server echoed different prompt token IDs')
                        tokens = choice.get('token_ids') or []
                        if tokens:
                            now = time.perf_counter_ns()
                            row['output_token_ids'].extend(tokens)
                            row['received_tokens'] += len(tokens)
                            row['token_events'].append({'monotonic_ns': now, 'wall_ns': time.time_ns(),
                                                        'token_count': len(tokens),
                                                        'cumulative_tokens': row['received_tokens']})
                            if trigger:
                                trigger.progress(index, row['received_tokens'])
                        if choice.get('finish_reason'):
                            row['finish_reason'] = choice['finish_reason']
            expected = {'prompt_tokens': input_tokens, 'completion_tokens': output_tokens}
            if row['usage'] is None or any(row['usage'].get(name) != count for name, count in expected.items()):
                raise ValueError(f'incorrect input/output lengths: {row["usage"]}; expected {expected}')
            if row['received_tokens'] != output_tokens:
                raise ValueError(f'received {row["received_tokens"]} token IDs, expected {output_tokens}')
            spec = (row.get('response_metrics') or {}).get('speculative_decoding')
            if spec and any(spec.get(name, 0) for name in ('num_spec_tokens', 'num_draft_tokens', 'draft_tokens')):
                raise ValueError(f'response unexpectedly contains speculative decoding: {spec}')
            row['summary'] = request_summary(row)
            row['status'] = 'complete'
        except Exception as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        finally:
            if trigger:
                trigger.request_finished(index)
            row['request_end_monotonic_ns'] = time.perf_counter_ns()
            row['request_end_wall_ns'] = time.time_ns()
        return row

    start = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=batch, thread_name_prefix='batch-decode') as executor:
        futures = [executor.submit(one, index) for index in range(batch)]
        barrier.wait()
        for future in as_completed(futures):
            row = future.result()
            case['requests'].append(row)
    if trigger:
        case['profile' if profile_options else 'hardware'] = trigger.finish()
    case['elapsed_s'] = (time.perf_counter_ns() - start) / 1e9
    case['requests'].sort(key=lambda row: row['request_index'])
    failed = [row['request_index'] for row in case['requests'] if row['status'] != 'complete']
    if failed:
        case.update(status='failed', failed_request_indices=failed)
        return case
    case.update(status='complete')
    rows = case['requests']
    pooled_decode_seconds = sum(row['summary']['decode_s'] for row in rows)
    case['whole_request_summary'] = {
        'prefill_ttft_s': summary([row['summary']['ttft_s'] for row in rows]),
        'per_request_decode_tokens_per_s': summary([row['summary']['decode_tokens_per_s'] for row in rows
                                                   if row['summary']['decode_tokens_per_s'] is not None]),
        'pooled_request_decode_tokens_per_s': sum(row['summary']['decode_tokens'] for row in rows) /
                                             pooled_decode_seconds if pooled_decode_seconds > 0 else None,
        'definition': 'request-local (last arrival-first arrival); includes time sharing with other prefill/decode',
    }
    case['common_full_decode_window'] = common_decode_window(rows, input_tokens, skip_tokens)
    case['near_4k_decode_window'] = common_decode_window(rows, input_tokens, skip_tokens, window_tokens)
    case['near_4k_decode_window']['context_reference_tokens'] = input_tokens
    case['near_4k_decode_window']['approximate_context_only'] = True
    near = case['near_4k_decode_window']
    near['reference_context_tokens'] = 4096
    near['maximum_reference_context_tokens'] = 4608
    near['eligible_for_near_4k_reference'] = bool(near['valid'] and input_tokens == 4096 and
        near.get('context_tokens_min', 0) >= 4096 and near.get('context_tokens_max', float('inf')) <= 4608)
    case['client_shared_decode_window_valid'] = case['common_full_decode_window']['valid']
    case['arrival_start_spread_ms'] = (max(row['request_start_monotonic_ns'] for row in rows) -
                                       min(row['request_start_monotonic_ns'] for row in rows)) / 1e6
    return case


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', default='http://127.0.0.1:8000')
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--service-container', default='qwen4-bf16-tp2',
                   help='local Docker container used only for verified loopback configuration fallback')
    p.add_argument('--service-config-evidence', '--service-info-json', dest='service_config_evidence', type=Path,
                   help='documented startup snapshot when /server_info is unavailable; revalidate live Docker identity before requests')
    p.add_argument('--batch-sizes', type=sizes, default=list(DEFAULT_BATCHES))
    p.add_argument('--capture-sizes', type=sizes, default=list(DEFAULT_BATCHES))
    p.add_argument('--input-tokens', type=positive, default=4096)
    p.add_argument('--output-tokens', type=positive, default=4096,
                   help='per request; default 4096 for a full 4096+4096 test; 256 is an explicit bounded-profile option')
    p.add_argument('--runs', type=positive, default=1)
    p.add_argument('--warmup-output-tokens', type=nonnegative, default=0,
                   help='optional separate concurrent warmup per batch; excluded from hot statistics')
    p.add_argument('--window-after-tokens', type=positive, default=32)
    p.add_argument('--window-tokens', type=positive, default=128)
    p.add_argument('--seed', type=int, default=20261211)
    p.add_argument('--timeout', type=positive, default=7200)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--prompts-json', type=Path,
                   help='optional JSON list of distinct exact prompt-token-ID arrays; must match input-tokens')
    p.add_argument('--profile', action='store_true', help='one extra profiled batch after measured hot runs')
    p.add_argument('--profile-only', action='store_true', help='only selected collectors, no timing baseline; uses explicit output-tokens')
    p.add_argument('--profile-output-tokens', type=positive, default=512,
                   help='output length for extra torch/HBM captures after full hot runs; default 512')
    p.add_argument('--hardware-hbm', action='store_true', help='one extra bounded physical-HBM capture per batch, separate from torch profiler')
    p.add_argument('--hardware-seconds', type=int, choices=range(1, 6), default=2)
    p.add_argument('--hardware-container', default='qwen4-bf16-tp2')
    p.add_argument('--profile-steps', type=positive, default=8)
    p.add_argument('--profile-delay', type=nonnegative, default=2)
    p.add_argument('--profile-metric', choices=METRICS, default='AiCoreNone')
    p.add_argument('--profile-cpu', action='store_true', help='include CPU activity; default is device-only')
    p.add_argument('--plan', action='store_true', help='print execution plan without HTTP/device/service operations')
    return p


def main(argv=None) -> int:
    p = parser()
    a = p.parse_args(argv)
    if a.warmup_output_tokens == 1:
        p.error('--warmup-output-tokens must be 0 or >=2')
    if a.output_tokens < 2:
        p.error('--output-tokens must be >=2 for decode throughput')
    if any(capture_bucket(batch, a.capture_sizes) is None for batch in a.batch_sizes):
        p.error('capture sizes do not cover requested batch sizes')
    profile = a.profile or (a.profile_only and not a.hardware_hbm)
    capture_output_tokens = a.output_tokens if a.profile_only else a.profile_output_tokens
    if profile and capture_output_tokens <= a.window_after_tokens + a.profile_delay + a.profile_steps + 8:
        p.error('output length is too short to trigger and complete the bounded profile window')
    if a.hardware_hbm and capture_output_tokens < 512:
        p.error('physical-HBM capture needs at least 512 output tokens per request')
    if a.hardware_hbm and a.output_dir:
        try:
            a.output_dir.resolve().relative_to(Path(__file__).resolve().parent.parent)
        except ValueError:
            p.error('hardware output-dir must be under deployment/ for the existing container mount')
    if not a.profile_only and a.output_tokens <= a.window_after_tokens:
        p.error('output length must exceed --window-after-tokens')
    plan = {'batch_sizes': a.batch_sizes, 'capture_sizes': a.capture_sizes,
            'expected_buckets_for_all_1_to_64': {str(n): capture_bucket(n, a.capture_sizes) for n in range(1, 65)},
            'input_tokens_per_request': a.input_tokens, 'output_tokens_per_request': a.output_tokens,
            'hot_runs_per_batch': 0 if a.profile_only else a.runs,
            'extra_profiled_runs_per_batch': int(profile),
            'extra_profiled_output_tokens_per_request': capture_output_tokens if profile else None,
            'extra_hardware_hbm_runs_per_batch': int(a.hardware_hbm),
            'extra_hardware_hbm_output_tokens_per_request': capture_output_tokens if a.hardware_hbm else None,
            'warmup_output_tokens': a.warmup_output_tokens,
            'maximum_concurrent_requests': max(a.batch_sizes),
            'required_service': 'already running, MTP disabled, configured capture sizes exactly as specified',
            'prompt_policy': 'distinct deterministic nonrepeating documents, exact sliced token IDs, independent cache salts',
            'primary_timing_scope': 'full decode iteration including metadata, forward, LM head, sampling; '
                                    'requires runtime or device cadence evidence',
            'device_ops_executed_by_this_tool': False,
            'hardware_counter_commands_requested': a.hardware_hbm}
    if a.hardware_hbm and not a.plan:
        # Actual counter command outcomes live in the per-case hardware record.
        plan.pop('device_ops_executed_by_this_tool')
    if a.plan:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    root = a.output_dir or Path(__file__).resolve().parent / 'results' / run_id
    root.mkdir(parents=True, exist_ok=False)
    output = root / 'client-results.json'
    record = {'schema_version': 1, 'run_id': run_id, 'plan': plan,
              'options': {key: str(value) if isinstance(value, Path) else value for key, value in vars(a).items()},
              'status': 'running', 'runs': [], 'limitations': [
                  'client TPS is streamed-token throughput, never MTP draft TPS or padded graph tokens/s',
                  'HTTP concurrency and configured capture buckets do not prove actual scheduler dispatch',
                  'profiled client timing contains instrumentation overhead and is excluded from the baseline',
                  'full 4096-output request spans 4K..8K; near-4K window/context range is reported separately',
                  'no measured arithmetic intensity is inferred from expected/model-estimated bytes or padding FLOPs']}

    def save():
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        temporary.replace(output)

    http = HTTP(a.base_url, a.timeout)
    save()
    print(f'Results: {output}', flush=True)
    try:
        info = load_service_info(http, a.service_config_evidence, evidence_dir=root,
                                 container=a.service_container, model=a.model)
        record['service_info'] = info
        record['service_contract'] = service_contract(info, a.batch_sizes, a.capture_sizes,
                                                       a.input_tokens, max(a.output_tokens, capture_output_tokens))
        before_metrics = http.text('/metrics')
        (root / 'metrics-before.txt').write_text(before_metrics)
        selected = prometheus_selected(before_metrics)
        busy = {key: value for key, value in selected.items()
                if ('num_requests_running' in key or 'num_requests_waiting' in key) and value > 0}
        if busy:
            raise ValueError(f'service is not idle before the controlled load: {busy}')
        if a.prompts_json:
            prompts = json.loads(a.prompts_json.read_text())
            if isinstance(prompts, dict):
                prompts = prompts['prompts']
        else:
            prompts = []
            for index in range(max(a.batch_sizes)):
                text = prompt_text(a.seed, index, a.input_tokens)
                tokenized = http.json('/tokenize', {'model': a.model, 'prompt': text, 'add_special_tokens': False})
                prompts.append(tokenized['tokens'][:a.input_tokens])
        if not isinstance(prompts, list) or len(prompts) < max(a.batch_sizes):
            raise ValueError('not enough prompts for the largest batch')
        prompts = prompts[:max(a.batch_sizes)]
        if any(not isinstance(ids, list) or len(ids) != a.input_tokens or
               any(type(token) is not int or token < 0 for token in ids) for ids in prompts):
            raise ValueError('all prompts must contain exactly input-tokens nonnegative integer token IDs')
        if len({tuple(ids) for ids in prompts}) != len(prompts):
            raise ValueError('duplicate prompts would bias expert/weight reuse; all requests must be distinct')
        record['prompts'] = prompts
        record['prompt_sha256'] = [hashlib.sha256(json.dumps(ids).encode()).hexdigest() for ids in prompts]
        save()
        for batch in a.batch_sizes:
            phases = []
            if a.warmup_output_tokens:
                phases.append(('warmup', a.warmup_output_tokens, 0))
            if not a.profile_only:
                phases.extend(('hot', a.output_tokens, i + 1) for i in range(a.runs))
            if profile:
                phases.append(('profiled', capture_output_tokens, 1))
            if a.hardware_hbm:
                phases.append(('hardware_profiled', capture_output_tokens, 1))
            for phase, count, repeat in phases:
                key = f'batchdecode-{run_id}-b{batch}-{phase}-{repeat}'
                options = None
                hardware_trigger = None
                hardware_directory = None
                if phase == 'hardware_profiled':
                    try:
                        from . import hardware
                    except ImportError:
                        import hardware
                    hardware_directory = root / (key + '-hbm')
                    hardware_directory.mkdir()
                    hardware_trigger = hardware.HBMTrigger(batch, a.window_after_tokens, a.hardware_seconds,
                                                           hardware_directory, a.hardware_container)
                if phase == 'profiled':
                    options = {'profile_prefix': key, 'delay_iterations': a.profile_delay,
                               'max_iterations': a.profile_steps, 'trigger_after_tokens': a.window_after_tokens,
                               'output_tokens': count,
                               'profiler_kwargs': {'aic_metrics': a.profile_metric,
                                                   'activities': ['CPU', 'NPU'] if a.profile_cpu else ['NPU']}}
                print(f'batch={batch} {phase} {a.input_tokens}-in/{count}-out per request', flush=True)
                result = run_batch(http, prompts[:batch], a.model, count, key, a.input_tokens,
                                   a.window_after_tokens, a.window_tokens, options, external_trigger=hardware_trigger)
                result.update(phase=phase, repeat=repeat,
                              expected_padded_capture_size=capture_bucket(batch, a.capture_sizes))
                record['runs'].append(result)
                save()
                if result['status'] != 'complete':
                    raise ValueError(f'failed requests in {key}; see saved per-request errors')
                if options and result['profile']['status'] != 'stopped':
                    raise ValueError(f'profile did not finish: {result["profile"]}')
                if hardware_trigger is not None:
                    result['client_timing_is_instrumented'] = True
                    (hardware_directory / 'client-results.json').write_text(json.dumps(result, indent=2))
                    if result['hardware']['status'] != 'complete':
                        raise ValueError(f'hardware collector did not finish: {result["hardware"]}')
                    hbm = hardware.summarize(hardware_directory, result)
                    (hardware_directory / 'hbm-summary.json').write_text(json.dumps(hbm, indent=2))
                    result['hbm_summary_file'] = str(hardware_directory / 'hbm-summary.json')
                    result['hbm_reference_window_eligible'] = hbm['eligible_for_near_4k_reference']
                    save()
                    if not hbm['eligible_for_near_4k_reference']:
                        raise ValueError('physical-HBM window is outside the near-4K reference')
                window = result['near_4k_decode_window']
                print(json.dumps({'batch': batch, 'phase': phase,
                                  'near_4k_per_request_decode_tps': window.get('mean_per_request_decode_tokens_per_s'),
                                  'near_4k_reference_eligible': window.get('eligible_for_near_4k_reference'),
                                  'whole_request_per_request_decode_tps_secondary': result['whole_request_summary']['per_request_decode_tokens_per_s'],
                                  'common_window_valid': window['valid'],
                                  'common_window_aggregate_tps': window.get('aggregate_decode_tokens_per_s'),
                                  'context_tokens': [window.get('context_tokens_min'), window.get('context_tokens_max')],
                                  'runtime_dispatch_verified': False}, ensure_ascii=False), flush=True)
        after_metrics = http.text('/metrics')
        (root / 'metrics-after.txt').write_text(after_metrics)
        end_selected = prometheus_selected(after_metrics)
        record['metric_deltas'] = {key: value - selected[key] for key, value in end_selected.items()
                                   if key in selected and key.split('{', 1)[0].endswith('_total')}
        if any(value > 0 for key, value in record['metric_deltas'].items() if 'spec_decode_num_' in key):
            raise ValueError('speculative decoding counters increased during an MTP-off measurement')
        record['status'] = 'complete'
        save()
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        save()
        print(f'{record["error"]}; partial results: {output}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
