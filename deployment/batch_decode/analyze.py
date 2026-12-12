#!/usr/bin/env python3
"""CPU-only analysis of batch client results, parsed NPU traces and dispatch logs.

Full graph-to-graph device cadence includes the forward, LM head/sampling and
preparation between forwards. It is distinct from the graph's own device span,
from host launch duration, and from unprofiled streamed request throughput.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import sys

try:
    from .benchmark import DEFAULT_BATCHES, capture_bucket, summary
except ImportError:
    from benchmark import DEFAULT_BATCHES, capture_bucket, summary

TARGET_STEP_MS = dict(zip(DEFAULT_BATCHES, (7.14, 8.31, 10.56, 14.68, 21.63, 27.18, 31.64, 38.24, 42.79)))
TARGET_AI = dict(zip(DEFAULT_BATCHES, (1.05, 1.64, 2.32, 3.02, 3.81, 4.42, 4.99, 6.13, 7.29)))
DYNAMIC_MODELS = {'', 'N/A', '-1', '4294967295', '18446744073709551615'}
GM_COLUMNS = ('aic_read_main_memory_datas(KB)', 'aic_write_main_memory_datas(KB)',
              'aiv_read_main_memory_datas(KB)', 'aiv_write_main_memory_datas(KB)')


def number(value, default=None):
    try:
        result = float(str(value).strip().strip('"'))
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def interval_union_us(intervals: list[tuple[float, float]]) -> float:
    total, end = 0., float('-inf')
    for lo, hi in sorted(intervals):
        if hi > end:
            total += hi - max(lo, end)
            end = hi
    return total


def load_kernels(path: Path) -> list[dict]:
    if path.is_dir():
        path = path / 'kernel_details.csv'
    with path.open(newline='') as source:
        reader = csv.DictReader(source)
        required = {'Device_id', 'Model ID', 'Task ID', 'Stream ID', 'Name', 'Start Time(us)', 'Duration(us)'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: missing CSV columns {sorted(required - set(reader.fieldnames or []))}')
        rows = []
        for index, raw in enumerate(reader):
            start, duration = number(raw['Start Time(us)']), number(raw['Duration(us)'])
            if start is None or duration is None or duration < 0:
                raise ValueError(f'{path}:{index + 2}: invalid start/duration')
            gm_values = [number(raw.get(key)) for key in GM_COLUMNS]
            rows.append({'csv_row': index + 2, 'device': raw['Device_id'].strip(),
                         'model_id': raw['Model ID'].strip(), 'task_id': raw['Task ID'].strip(),
                         'stream_id': raw['Stream ID'].strip(), 'name': raw['Name'],
                         'type': raw.get('Type'), 'core': raw.get('Accelerator Core'),
                         'input_shapes': raw.get('Input Shapes'), 'output_shapes': raw.get('Output Shapes'),
                         'start_us': start, 'end_us': start + duration, 'duration_us': duration,
                         'gm_read_write_bytes': sum(item or 0 for item in gm_values) * 1024
                                                if any(item is not None for item in gm_values) else None,
                         'cube_executed_fops': number(raw.get('aic_cube_fops')),
                         'vector_mixed_fops': number(raw.get('aiv_vector_fops'))})
    return sorted(rows, key=lambda row: (row['start_us'], row['csv_row']))


def signature(row: dict) -> tuple:
    return (row['stream_id'], row['task_id'], row['name'], row['type'], row['core'])


def graph_replays(rows: list[dict]) -> list[dict]:
    """Find repeated captured task sequences, without assuming total/steps=forward.

    Graph Model ID + repeated task identity delimit replay occurrences. Keep the
    last observed occurrence as possibly truncated; cadence uses only adjacent
    complete anchors. Validate stable task signatures rather than silently using
    partial graph coverage as a speed improvement.
    """
    groups = defaultdict(list)
    for row in rows:
        if row['model_id'] not in DYNAMIC_MODELS:
            groups[(row['device'], row['model_id'])].append(row)
    results = []
    for (device, model), tasks in groups.items():
        frequencies = Counter(signature(row) for row in tasks)
        # Earliest repeated task, not the smallest task ID: graph IDs can wrap.
        anchor = next((row for row in tasks if frequencies[signature(row)] >= 2), None)
        if anchor is None:
            continue
        identity = signature(anchor)
        starts = [index for index, row in enumerate(tasks) if signature(row) == identity]
        cycles = []
        for occurrence, lo_index in enumerate(starts):
            hi_index = starts[occurrence + 1] if occurrence + 1 < len(starts) else len(tasks)
            cycle_tasks = tasks[lo_index:hi_index]
            lo = tasks[lo_index]['start_us']
            end = max(row['end_us'] for row in cycle_tasks)
            cycles.append({'occurrence': occurrence, 'start_us': lo, 'end_us': end,
                           'forward_span_ms': (end - lo) / 1000,
                           'task_count': len(cycle_tasks),
                           'task_signature_count': len({signature(row) for row in cycle_tasks}),
                           'task_signature_hash': _hash_signatures(cycle_tasks),
                           'raw_task_signature_hash': _hash_signatures(cycle_tasks, normalize_collectives=False),
                           'last_occurrence_may_be_truncated': occurrence == len(starts) - 1})
        # Interior cycles must match each other. The capture's final cycle may
        # legitimately be cut short and is excluded from span statistics below.
        interior = cycles[:-1]
        stable = len({cycle['task_signature_hash'] for cycle in interior}) == 1
        periods = [(right['start_us'] - left['start_us']) / 1000
                   for left, right in zip(cycles, cycles[1:])]
        results.append({'device': device, 'model_id': model, 'anchor_signature': list(identity),
                        'replay_count': len(cycles), 'complete_replays': len(interior),
                        'stable_complete_task_sequence': stable,
                        'task_identity_normalization': 'anonymous HCCL names use stable operation Type; per-execution sequence suffix is excluded, collective multiplicity preserved',
                        'graph_forward_device_span_ms': summary([cycle['forward_span_ms'] for cycle in interior]),
                        'graph_to_graph_device_cadence_ms': summary(periods),
                        'cycles': cycles})
    return sorted(results, key=lambda item: (item['device'],
                                             -(item['graph_forward_device_span_ms']['median'] or 0)))


def _hash_signatures(rows: list[dict], normalize_collectives: bool = True) -> str:
    import hashlib
    # Device tasks from different streams may interleave differently. Validate
    # the task multiset rather than imposing a cross-stream order.
    ids = []
    for row in rows:
        identity = signature(row)
        if (normalize_collectives and row.get('core') == 'COMMUNICATION'
                and row.get('task_id') in ('N/A', '')
                and (row.get('type') or '').startswith('hcom_')):
            # CANN increments hcom_allReduce__<group>_<sequence>_<rank>
            # every execution, even when the captured graph is unchanged.
            identity = (row['stream_id'], row['task_id'], row['type'], row['type'], row['core'])
        ids.append(identity)
    ids.sort(key=repr)
    return hashlib.sha256(repr(ids).encode()).hexdigest()


def trace_summary(rows: list[dict]) -> dict:
    graphs = graph_replays(rows)
    devices = []
    for device in sorted({row['device'] for row in rows}):
        candidates = [graph for graph in graphs if graph['device'] == device]
        if not candidates:
            devices.append({'device': device, 'primary_graph': None,
                            'reason': 'no repeated captured graph task identity; cannot infer a full step'})
            continue
        primary = candidates[0]
        cycles = primary['cycles']
        all_tasks = [row for row in rows if row['device'] == device]
        begins = [row['start_us'] for row in all_tasks]
        periods = []
        for left, right in zip(cycles, cycles[1:]):
            lo, hi = left['start_us'], right['start_us']
            tasks = all_tasks[bisect_left(begins, lo):bisect_left(begins, hi)]
            active = interval_union_us([(row['start_us'], min(row['end_us'], hi)) for row in tasks])
            graph_tasks = [row for row in tasks if row['model_id'] == primary['model_id']]
            # SuperKernel children may carry the dynamic model sentinel even
            # while executing inside a captured forward. Classify by the
            # measured forward time interval, not by Model ID inequality.
            inside_dynamic = [row for row in tasks if row['model_id'] != primary['model_id']
                              and row['start_us'] < left['end_us']]
            outside = [row for row in tasks if row['start_us'] >= left['end_us']]
            counter_present = any(row['gm_read_write_bytes'] is not None for row in tasks)
            periods.append({'start_us': lo, 'end_us': hi, 'full_device_cadence_ms': (hi - lo) / 1000,
                            'all_device_task_union_ms': active / 1000,
                            'device_idle_or_host_wait_ms': max(0, (hi - lo - active) / 1000),
                            'forward_graph_span_ms': left['forward_span_ms'],
                            'outside_graph_wall_ms': (hi - left['end_us']) / 1000,
                            'outside_graph_task_sum_ms': sum(row['duration_us'] for row in outside) / 1000,
                            'outside_graph_task_union_ms': interval_union_us([
                                (row['start_us'], min(row['end_us'], hi)) for row in outside]) / 1000,
                            'dynamic_id_tasks_inside_forward_count': len(inside_dynamic),
                            'dynamic_id_tasks_inside_forward_sum_ms': sum(
                                row['duration_us'] for row in inside_dynamic) / 1000,
                            'outside_graph_classification': 'task begins after captured forward end; dynamic Model ID alone is not outside-graph proof',
                            'forward_task_count': len(graph_tasks), 'outside_graph_task_count': len(outside),
                            'gm_read_write_bytes': sum(row['gm_read_write_bytes'] or 0 for row in tasks)
                                                   if counter_present else None,
                            'cube_executed_fops': sum(row['cube_executed_fops'] or 0 for row in tasks)
                                                  if any(row['cube_executed_fops'] is not None for row in tasks) else None,
                            'outside_graph_top_tasks': _task_groups(outside)[:12]})
        devices.append({'device': device, 'primary_graph': primary,
                        'primary_graph_selection': 'longest median graph span; verify it is the target forward graph '
                                                   'using task/shape evidence and MTP-off service contract',
                        'full_decode_device_cadence_ms': summary([row['full_device_cadence_ms'] for row in periods]),
                        'periods': periods,
                        'graph_only_is_not_full_step': True,
                        'full_cadence_scope': 'one forward-graph start to the next: forward + all intervening '
                                              'LM head, sampling, preparation and idle/host waits; cyclic steady-step '
                                              'boundary rather than the graph span',
                        'latency_caveat': 'profile instrumentation overhead is included; not unprofiled client TPS'})
    return {'devices': devices, 'graph_candidates': graphs,
            'sum_across_tp_ranks_is_not_latency': True,
            'memory_counter_scope': 'CANN aic/aiv main-memory accesses are GM counters, not proof of physical HBM bytes',
            'vector_fops_scope': 'mixed vector fops may include integer/misc operations; not counted as useful floating point work'}



def bound_trace_to_client_window(trace: dict, window_ns: list[int] | None) -> dict:
    """Keep full-step cadence strictly inside the independently recorded ~4K window."""
    if window_ns is None:
        trace['bounded_to_near_4k_client_window'] = False
        return trace
    lo, hi = (value / 1000 for value in window_ns)
    for device in trace['devices']:
        periods = device.get('periods', [])
        selected = [row for row in periods if lo <= row['start_us'] and row['end_us'] <= hi]
        device['all_captured_full_decode_device_cadence_ms'] = device.get('full_decode_device_cadence_ms')
        device['all_captured_period_count'] = len(periods)
        device['periods'] = selected
        device['full_decode_device_cadence_ms'] = summary([row['full_device_cadence_ms'] for row in selected])
        device['periods_outside_near_4k_window'] = len(periods) - len(selected)
    trace['bounded_to_near_4k_client_window'] = True
    trace['near_4k_client_window_wall_ns_approx'] = window_ns
    trace['window_alignment_caveat'] = 'client arrival times approximate device token progress; exact sequence lengths require runtime rows'
    return trace


def _task_groups(rows: list[dict]) -> list[dict]:
    groups = defaultdict(lambda: {'count': 0, 'sum_us': 0., 'gm_bytes': 0.})
    for row in rows:
        group = groups[row['name']]
        group['count'] += 1
        group['sum_us'] += row['duration_us']
        group['gm_bytes'] += row['gm_read_write_bytes'] or 0
    return [{'name': name, **values} for name, values in sorted(groups.items(), key=lambda item: -item[1]['sum_us'])]



def log_timestamp(line: str, year: int = 2026) -> tuple[int | None, int | None]:
    """Prefer docker logs --timestamps nanosecond prefixes over second-only INFO time."""
    precise = re.search(r'\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?Z', line)
    if precise:
        second = datetime.strptime(precise.group(1), '%Y-%m-%dT%H:%M:%S').replace(tzinfo=timezone.utc)
        fraction = precise.group(2) or ''
        return int(second.timestamp()) * 1_000_000_000 + int(fraction.ljust(9, '0') or 0), 10 ** (9 - len(fraction))
    coarse = re.search(r'\b(\d{2})-(\d{2})\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?', line)
    if coarse:
        month, day, hour, minute, second = map(int, coarse.groups()[:5])
        stamp = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
        fraction = (coarse.group(6) or '')[:9]
        return int(stamp.timestamp()) * 1_000_000_000 + int(fraction.ljust(9, '0') or 0), 10 ** (9 - len(fraction))
    return None, None


def parse_dispatch_tables(text: str, year: int = 2026) -> list[dict]:
    """Parse native --cudagraph-metrics markdown tables without requiring new hooks."""
    timestamp = None
    columns = None
    tables, table = [], None
    for line_number, raw in enumerate(text.splitlines(), 1):
        parsed_timestamp, _ = log_timestamp(raw, year)
        if parsed_timestamp is not None:
            timestamp = parsed_timestamp
        if '| Unpadded Tokens' in raw and '| Padded Tokens' in raw:
            # Logging frameworks may prepend their usual prefix to every line.
            header = raw[raw.index('|'):]
            columns = [item.strip() for item in header.strip('|').split('|')]
            table = {'log_timestamp_ns': timestamp, 'header_line': line_number, 'rows': []}
            tables.append(table)
            continue
        if columns is None:
            continue
        if '|' not in raw:
            if raw.strip():
                columns = None
            continue
        cells = [item.strip() for item in raw[raw.index('|'):].strip('|').split('|')]
        if len(cells) != len(columns):
            columns = None
            continue
        if all(not cell or set(cell) <= {'-', ':', ' '} for cell in cells):
            continue
        row = dict(zip(columns, cells))
        try:
            table['rows'].append({'actual_tokens': int(row['Unpadded Tokens']),
                                  'padded_tokens': int(row['Padded Tokens']),
                                  'padding_tokens': int(row['Num Paddings']),
                                  'runtime_mode': row['Runtime Mode'], 'count': int(row['Count']),
                                  'source_line': line_number})
        except (KeyError, ValueError):
            columns = None
    return tables


def dispatch_evidence(tables: list[dict], window_ns: list[int] | None, actual: int,
                      captures=DEFAULT_BATCHES, log_interval_s=10.) -> dict:
    expected = capture_bucket(actual, captures)
    selected = []
    for table in tables:
        timestamp = table['log_timestamp_ns']
        # Only whole logger intervals inside the all-request decode window.
        if window_ns is not None and (timestamp is None or
                                     timestamp - log_interval_s * 1e9 < window_ns[0] or
                                     timestamp > window_ns[1]):
            continue
        selected.extend({**row, 'log_timestamp_ns': timestamp} for row in table['rows'])
    matches = [row for row in selected if row['actual_tokens'] == actual and
               row['padded_tokens'] == expected and 'FULL' in row['runtime_mode']]
    varying = [row for row in selected if row not in matches]
    verified = bool(matches) and not varying and window_ns is not None
    return {'verified': verified, 'source': 'native cudagraph metrics, not helper output',
            'expected_actual_requests': actual, 'expected_padded_requests': expected,
            'tokens_equal_requests_requires_mtp_off_and_query_length_one': True,
            'verified_step_count': sum(row['count'] for row in matches),
            'matching_rows': matches, 'varying_batch_or_graph_rows': varying,
            'whole_log_intervals_required_inside_common_decode_window': True,
            'log_interval_s_assumed': log_interval_s,
            'reason_if_unverified': None if verified else 'no fully enclosed pure matching dispatch interval, '
                                                          'or varying batch/graph rows were observed'}




def dispatch_coverage(tables: list[dict], captures=DEFAULT_BATCHES) -> dict:
    """Use naturally observed tail batches to audit padding without extra requests."""
    counts = defaultdict(Counter)
    invalid = []
    for table in tables:
        for row in table['rows']:
            if 'FULL' not in row['runtime_mode']:
                continue
            actual, padded = row['actual_tokens'], row['padded_tokens']
            counts[actual][padded] += row['count']
            expected = capture_bucket(actual, captures)
            if not 1 <= actual <= 64 or padded != expected or row['padding_tokens'] != padded - actual:
                invalid.append({**row, 'expected_padded_tokens': expected,
                                'log_timestamp_ns': table['log_timestamp_ns']})
    observed = sorted(actual for actual in counts if 1 <= actual <= 64)
    return {'scope': 'all observed FULL dispatch tables from this supplied service-log epoch; not a ~4K performance measurement',
            'requires_same_mtp_off_service_epoch_and_one_decode_token_per_request': True,
            'observed_actual_batches': observed, 'unobserved_actual_batches': sorted(set(range(1, 65)) - set(observed)),
            'observed_bucket_counts': {str(actual): {str(padded): count for padded, count in sorted(pads.items())}
                                       for actual, pads in sorted(counts.items())},
            'invalid_mappings': invalid, 'all_observed_mappings_match_ceiling_rule': bool(observed) and not invalid,
            'all_1_to_64_observed': len(observed) == 64, 'extra_requests_sent': False}


def parse_iteration_logs(text: str, year: int = 2026) -> list[dict]:
    """Parse native iteration timer logs; durations include preparation and sample.

    Records are delivered asynchronously after event completion, so timestamps
    mark the log observation rather than exact step start/end. Do not relabel
    the aggregate context-token count as an individual request's sequence length.
    """
    pattern = re.compile(
        r'Iteration\((\d+)\):\s*(\d+) context requests,\s*(\d+) context tokens,\s*'
        r'(\d+) generation requests,\s*(\d+) generation tokens'
        r'(?:, iteration elapsed time:\s*([\d.]+) ms)?')
    records = []
    for line_number, line in enumerate(text.splitlines(), 1):
        match = pattern.search(line)
        if not match:
            continue
        timestamp, resolution = log_timestamp(line, year)
        fields = list(map(int, match.groups()[:5]))
        records.append(dict(zip(('iteration', 'context_requests', 'context_tokens',
                                 'generation_requests', 'generation_tokens'), fields),
                            elapsed_ms=number(match.group(6)), log_timestamp_ns=timestamp,
                            timestamp_resolution_ns=resolution,
                            dummy='(dummy)' in line, source_line=line_number))
    return records


def iteration_evidence(rows: list[dict], window_ns: list[int] | None, actual: int,
                       alignment_margin_s: float = .1) -> dict:
    selected, varying = [], []
    for row in rows:
        timestamp = row['log_timestamp_ns']
        if window_ns is None or timestamp is None:
            continue
        resolution = row.get('timestamp_resolution_ns') or 1_000_000_000
        if (timestamp < window_ns[0] + alignment_margin_s * 1e9 or
                timestamp + resolution > window_ns[1] - alignment_margin_s * 1e9):
            continue
        valid = (not row['dummy'] and row['context_requests'] == row['context_tokens'] == 0 and
                 row['generation_requests'] == row['generation_tokens'] == actual)
        (selected if valid else varying).append(row)
    return {'source': 'native nonblocking worker iteration timer, before execute_model through after sample_tokens',
            'actual_batch_verified': bool(selected), 'record_count': len(selected),
            'full_decode_iteration_device_ms': summary([row['elapsed_ms'] for row in selected
                                                        if row['elapsed_ms'] is not None]),
            'iteration_index_min': min((row['iteration'] for row in selected), default=None),
            'iteration_index_max': max((row['iteration'] for row in selected), default=None),
            'varying_or_prefill_records': varying, 'matching_records': selected,
            'log_alignment_margin_s': alignment_margin_s,
            'scope': 'full worker iteration including metadata + forward + LM head + sample and host submit gaps; '
                     'engine scheduling gaps between worker calls require client or graph-to-graph cadence evidence',
            'individual_sequence_length_not_available_in_this_log': True,
            'timestamp_caveat': 'timing records are delivered asynchronously; log time is not the timed interval boundary. '
                                'Prefer docker logs --timestamps for sub-second ~4K windows; whole timestamp bins must fit.'}


def load_runtime_records(path: Path) -> list[dict]:
    """Accept explicit optional instrumentation JSONL. No runtime hooks are installed."""
    text = path.read_text()
    if text.lstrip().startswith('['):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def runtime_summary(rows: list[dict], actual: int, captures=DEFAULT_BATCHES,
                    case_key: str | None = None) -> dict:
    expected = capture_bucket(actual, captures)
    selected, excluded = [], []
    for row in rows:
        request_ids = row.get('request_ids') or []
        if case_key and not request_ids and not str(row.get('case_key', '')).startswith(case_key):
            continue
        if case_key and request_ids and not all(case_key in request_id for request_id in request_ids):
            continue
        actual_rows = row.get('num_actual_requests', row.get('num_reqs'))
        padded = row.get('padded_num_requests', row.get('padded_num_reqs'))
        queries = row.get('query_lens')
        mtp = row.get('num_speculative_tokens', row.get('speculative_tokens'))
        seq = row.get('seq_lens')
        valid = (actual_rows == actual and padded == expected and row.get('is_decode') is True and
                 isinstance(queries, list) and len(queries) == actual and all(item == 1 for item in queries) and
                 mtp == 0 and isinstance(seq, list) and len(seq) == actual)
        if valid:
            selected.append(row)
        else:
            excluded.append(row)
    by_rank = defaultdict(list)
    near_rows = [row for row in selected if min(row['seq_lens']) >= 4096 and max(row['seq_lens']) <= 4608]
    for row in near_rows:
        by_rank[str(row.get('rank', 'unknown'))].append(row)
    return {'verified': bool(selected), 'matching_record_count': len(selected),
            'matching_near_4k_record_count': len(near_rows),
            'observed_padded_capture_sizes': sorted({row.get('padded_num_requests', row.get('padded_num_reqs')) for row in selected}),
            'expected_actual_requests': actual, 'expected_padded_requests': expected,
            'varying_or_unproven_records': excluded,
            'context_tokens_min': min((min(row['seq_lens']) for row in selected), default=None),
            'context_tokens_max': max((max(row['seq_lens']) for row in selected), default=None),
            'ranks': {rank: {'record_count': len(items),
                             'full_step_wall_ms': summary([row['full_step_wall_ms'] for row in items
                                                           if number(row.get('full_step_wall_ms'), 0) > 0 and
                                                           row.get('timing_scope') == 'full_decode_step']),
                             'full_step_device_ms': summary([row['full_step_device_ms'] for row in items
                                                             if number(row.get('full_step_device_ms'), 0) > 0 and
                                                             row.get('timing_scope') == 'full_decode_step']),
                             'forward_device_ms': summary([row['forward_device_ms'] for row in items
                                                           if number(row.get('forward_device_ms'), 0) > 0])}
                      for rank, items in by_rank.items()},
            'timing_contract': 'full_step values require timing_scope=full_decode_step and must include '
                               'metadata/preparation + forward + LM head + sample; forward-only timing is never promoted'}


def intensity_report(batch: int, work_model: dict | None, trace: dict | None,
                     physical_hbm: dict | None = None) -> dict:
    """Keep useful/model FLOPs, padded execution counts, GM and physical HBM separate."""
    model = ((work_model or {}).get('batches') or {}).get(str(batch), {})
    useful = number(model.get('useful_flops_per_step_per_rank'))
    estimated_hbm = number(model.get('estimated_hbm_bytes_per_step_per_rank'))
    result = {'reference_useful_flops_per_hbm_byte': TARGET_AI.get(batch),
              'useful_flops_per_step_per_rank_estimate': useful,
              'work_model_provenance': (work_model or {}).get('provenance'),
              'estimated_hbm_bytes_per_step_per_rank': estimated_hbm,
              'estimated_useful_flops_per_estimated_hbm_byte': useful / estimated_hbm
                 if useful is not None and estimated_hbm and estimated_hbm > 0 else None,
              'measured_physical_hbm': None, 'gm_counter_observations': [],
              'padding_policy': 'use actual batch for useful FLOPs; padded capture rows and Cube execution padding '
                                'are not useful model work',
              'expert_reuse_policy': 'distinct prompts; estimate expected expert union with '
                                     'E*(1-(1-topk/E)**B), not one shared top-k set for the whole batch',
              'actual_expert_union': None,
              'actual_expert_union_source': 'not captured; do not infer actual routing from an occupancy model'}
    experts = number(model.get('num_experts'))
    topk = number(model.get('top_k'))
    if experts and topk is not None:
        if not 0 <= topk <= experts:
            raise ValueError('work model requires 0<=top_k<=num_experts')
        result['expected_expert_union_per_layer_estimate'] = experts * (1 - (1 - topk / experts) ** batch)
    if trace:
        for device in trace['devices']:
            periods = device.get('periods', [])
            gm = [row['gm_read_write_bytes'] for row in periods if row['gm_read_write_bytes'] is not None]
            executions = [row['cube_executed_fops'] for row in periods if row['cube_executed_fops'] is not None]
            mean_gm = statistics.mean(gm) if gm else None
            result['gm_counter_observations'].append({'device': device['device'],
                                                      'gm_bytes_per_full_cadence': summary(gm),
                                                      'cube_executed_fops_per_full_cadence': summary(executions),
                                                      'estimated_useful_flops_per_gm_byte': useful / mean_gm
                                                         if useful is not None and mean_gm else None,
                                                      'scope': 'GM counter denominator, not physical HBM; '
                                                               'execution FLOPs do not become useful FLOPs'})
    if physical_hbm:
        required = ('window_wall_ns', 'completed_decode_steps', 'actual_batch_size', 'ranks', 'provenance')
        if any(key not in physical_hbm for key in required) or physical_hbm.get('physical_hbm') is not True:
            raise ValueError('physical HBM input requires explicit physical_hbm=true, window, steps, batch, ranks and provenance')
        if physical_hbm['actual_batch_size'] != batch or physical_hbm['completed_decode_steps'] <= 0:
            raise ValueError('physical HBM measurement has incorrect batch/step count')
        steps = physical_hbm['completed_decode_steps']
        observations = []
        boundary_steps = number(physical_hbm.get('conservative_boundary_uncertainty_steps'), 0)
        if boundary_steps < 0 or boundary_steps > steps:
            raise ValueError('physical HBM boundary uncertainty must be between zero and completed steps')
        for rank in physical_hbm['ranks']:
            read, write = number(rank.get('read_bytes')), number(rank.get('write_bytes'))
            if read is None or write is None or read < 0 or write < 0:
                raise ValueError('physical HBM rank requires nonnegative measured read_bytes/write_bytes')
            per_step = (read + write) / steps
            observations.append({'rank': rank['rank'], 'hbm_bytes_per_step': per_step,
                                 'estimated_useful_flops_per_measured_hbm_byte': useful / per_step
                                    if useful is not None and per_step > 0 else None,
                                 'estimated_useful_flops_per_measured_hbm_byte_boundary_lower':
                                     useful * max(0, steps - boundary_steps) / (read + write)
                                     if useful is not None and read + write > 0 else None,
                                 'boundary_lower_definition': 'credit only completed steps minus the conservative endpoint uncertainty; retain all measured HBM bytes'})
        result['measured_physical_hbm'] = {'provenance': physical_hbm['provenance'],
                                          'runtime_dispatch_verified_in_input': physical_hbm.get('runtime_dispatch_verified'),
                                          'eligible_for_near_4k_reference_in_input': physical_hbm.get('eligible_for_near_4k_reference'),
                                          'context_tokens_observed': [physical_hbm.get('context_tokens_min'), physical_hbm.get('context_tokens_max')],
                                          'boundary_uncertainty_steps': physical_hbm.get('conservative_boundary_uncertainty_steps'),
                                          'boundary_relative_uncertainty': physical_hbm.get('conservative_relative_boundary_uncertainty'),
                                          'window_wall_ns': physical_hbm['window_wall_ns'],
                                          'completed_decode_steps': steps, 'ranks': observations,
                                          'numerator_scope': 'useful mathematical FLOPs remain a model estimate unless separately proven'}
    return result


def find_case(manifest: dict, key: str | None, batch: int | None) -> dict | None:
    runs = manifest.get('runs', [])
    if key:
        candidates = [row for row in runs if row['key'] == key]
    elif batch is not None:
        candidates = [row for row in runs if row['requested_batch_size'] == batch and row.get('phase') == 'hot']
    else:
        candidates = runs
    if len(candidates) != 1:
        raise ValueError(f'select one manifest run using --case-key; matching runs={len(candidates)}')
    return candidates[0]


def verdict(batch: int, mtp_off: bool, runtime: dict | None, dispatch: dict | None,
            trace: dict | None, client_case: dict | None, iteration: dict | None = None,
            evidence_case: dict | None = None) -> dict:
    """Only complete decode timing can be compared with the full-step target."""
    target = TARGET_STEP_MS.get(batch)
    evidence = []
    # Prefer direct full-step wall/device measurements, never forward-only rows.
    if runtime:
        for rank, row in runtime['ranks'].items():
            for key in ('full_step_wall_ms', 'full_step_device_ms'):
                if row[key]['count']:
                    evidence.append({'rank': rank, 'scope': key, 'ms': row[key]['mean'],
                                     'statistics': row[key], 'profiled': None})
    if iteration and iteration['full_decode_iteration_device_ms']['count']:
        stat = iteration['full_decode_iteration_device_ms']
        evidence.append({'rank': 'output_worker', 'scope': 'full_worker_iteration_device_ms',
                         'ms': stat['mean'], 'statistics': stat, 'profiled': None})
    if trace:
        for device in trace['devices']:
            stat = device.get('full_decode_device_cadence_ms')
            primary = device.get('primary_graph') or {}
            if stat and stat['count'] and primary.get('stable_complete_task_sequence'):
                evidence.append({'rank': device['device'], 'scope': 'full_decode_graph_to_graph_device_cadence_ms',
                                 'ms': stat['mean'], 'statistics': stat, 'profiled': True})
    client = None
    if client_case and client_case.get('phase') == 'hot':
        window = client_case.get('near_4k_decode_window') or {}
        per = window.get('mean_per_request_decode_tokens_per_s')
        if window.get('valid') and per and per > 0:
            client = {'scope': 'unprofiled common-window client ms/token/request',
                      'ms': 1000 / per, 'context_tokens': [window.get('context_tokens_min'), window.get('context_tokens_max')],
                      'not_a_direct_device_timer': True}
    proof = bool((runtime and runtime.get('verified')) or (dispatch and dispatch.get('verified')))
    # The client measurement remains primary for production-visible full progress;
    # direct runtime/cadence evidence separately explains where that time goes.
    slowest = max((item['ms'] for item in evidence), default=None)
    near = ((evidence_case or client_case or {}).get('near_4k_decode_window') or {})
    context_ok = near.get('eligible_for_near_4k_reference') is True
    # B1's 7.14ms target requires its new physical graph1. Historical B1
    # dispatched to graph2 is valid diagnostic data, not that acceptance case.
    physical_target_compatible = batch != 1 or bool(
        (runtime and runtime.get('verified') and runtime.get('observed_padded_capture_sizes') == [1])
        or (dispatch and dispatch.get('verified') and dispatch.get('expected_padded_requests') == 1))
    eligible = mtp_off and proof and context_ok and physical_target_compatible and target is not None and slowest is not None
    client_eligible = bool(mtp_off and proof and context_ok and physical_target_compatible and target is not None and client)
    return {'target_full_decode_step_ms': target, 'mtp_off_proven_from_server_info': mtp_off,
            'actual_and_padded_dispatch_proven': proof, 'full_step_timing_evidence': evidence,
            'target_physical_batch_compatible': physical_target_compatible,
            'near_4k_context_window_eligible': context_ok,
            'context_tokens_observed': [near.get('context_tokens_min'), near.get('context_tokens_max')],
            'unprofiled_client_observation': client,
            'slowest_rank_full_step_ms': slowest,
            'full_step_target_met': slowest <= target if eligible else None,
            'acceptance_status': 'full_step_scope_comparison_available' if eligible else 'insufficient_scope_or_runtime_dispatch_evidence',
            'forward_graph_alone_never_satisfies_target': True,
            'production_target_met': client['ms'] <= target if client_eligible else None,
            'production_verdict_scope': 'unprofiled all-request ~4K client wall progress includes worker, scheduler and delivery gaps; '
                                        'worker-device timing is a separate diagnostic',
            'profile_instrumentation_overhead_included': bool(trace)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--case-key')
    p.add_argument('--baseline-case-key', help='optional unprofiled hot run for client comparison alongside a profiled case')
    p.add_argument('--batch-size', type=int, choices=range(1, 65), required=True)
    p.add_argument('--trace', type=Path, action='append', default=[], help='parsed ASCEND_PROFILER_OUTPUT dir or kernel_details.csv; one per rank')
    p.add_argument('--service-log', type=Path, help='native --cudagraph-metrics log snapshot')
    p.add_argument('--runtime-records', type=Path, help='optional opt-in JSONL conforming to runtime-record.schema.json')
    p.add_argument('--log-interval-s', type=float, default=10.)
    p.add_argument('--year', type=int, default=2026)
    p.add_argument('--log-alignment-margin-s', type=float, default=.1)
    p.add_argument('--work-model', type=Path, help='explicit model-estimated useful FLOPs/bytes; never hardware counters')
    p.add_argument('--physical-hbm', type=Path, help='already collected physical HBM bytes with matched completed-step count')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    if not any((a.manifest, a.trace, a.service_log, a.runtime_records, a.physical_hbm)):
        p.error('provide at least one existing evidence input')
    manifest = json.loads(a.manifest.read_text()) if a.manifest else None
    case = find_case(manifest, a.case_key, a.batch_size) if manifest else None
    baseline = find_case(manifest, a.baseline_case_key, a.batch_size) if manifest and a.baseline_case_key else case
    if case and case['requested_batch_size'] != a.batch_size:
        p.error('selected case has a different requested batch size')
    captures = ((manifest or {}).get('plan') or {}).get('capture_sizes', list(DEFAULT_BATCHES))
    window = ((case or {}).get('common_full_decode_window') or {}).get('window_wall_ns_approx')
    near_window = ((case or {}).get('near_4k_decode_window') or {}).get('window_wall_ns_approx')
    mtp_off = ((manifest or {}).get('service_contract') or {}).get('mtp_enabled') is False
    rows = [row for path in a.trace for row in load_kernels(path)]
    trace = trace_summary(sorted(rows, key=lambda row: (row['start_us'], row['csv_row']))) if rows else None
    if trace:
        trace = bound_trace_to_client_window(trace, near_window)
    runtime = runtime_summary(load_runtime_records(a.runtime_records), a.batch_size, captures,
                              (case or {}).get('key')) if a.runtime_records else None
    service_log = a.service_log.read_text(errors='replace') if a.service_log else None
    tables = parse_dispatch_tables(service_log, a.year) if service_log is not None else []
    physical_hbm = json.loads(a.physical_hbm.read_text()) if a.physical_hbm else None
    dispatch = dispatch_evidence(tables,
                                 window, a.batch_size, captures, a.log_interval_s) if service_log is not None else None
    iteration = iteration_evidence(parse_iteration_logs(service_log, a.year), near_window, a.batch_size,
                                   a.log_alignment_margin_s) if service_log is not None else None
    iteration_full = iteration_evidence(parse_iteration_logs(service_log, a.year), window, a.batch_size,
                                        a.log_alignment_margin_s) if service_log is not None else None
    hbm_iterations = iteration_evidence(parse_iteration_logs(service_log, a.year), physical_hbm.get('window_wall_ns'),
                                        a.batch_size, a.log_alignment_margin_s) if service_log is not None and physical_hbm else None
    result = {'schema_version': 1, 'batch_size': a.batch_size,
              'expected_padded_capture_size': capture_bucket(a.batch_size, captures),
              'observed_padded_capture_sizes': sorted(set((runtime or {}).get('observed_padded_capture_sizes', []) +
                    [row['padded_tokens'] for row in (dispatch or {}).get('matching_rows', [])] +
                    [row['padded_tokens'] for row in (dispatch or {}).get('varying_batch_or_graph_rows', [])])),
              'runtime_dispatch_verified': mtp_off and bool((runtime or {}).get('verified') or (dispatch or {}).get('verified')),
              'observed_runtime_dispatch': runtime, 'observed_native_dispatch_tables': dispatch,
              'observed_native_near_4k_iteration_timings': iteration,
              'observed_full_dispatch_coverage_in_supplied_epoch': dispatch_coverage(tables, captures),
              'hardware_window_iteration_evidence': hbm_iterations,
              'observed_native_whole_decode_iteration_timings_secondary': iteration_full,
              'client_case_key': (case or {}).get('key'), 'trace': trace,
              'arithmetic_intensity': intensity_report(a.batch_size,
                  json.loads(a.work_model.read_text()) if a.work_model else None, trace,
                  physical_hbm),
              'baseline_client_case_key': (baseline or {}).get('key'),
              'verdict': verdict(a.batch_size, mtp_off, runtime, dispatch, trace, baseline, iteration, case),
              'evidence_files': {key: [str(path) for path in value] if isinstance(value, list) else
                                str(value) if isinstance(value, Path) else value for key, value in vars(a).items()},
              'no_device_or_service_commands_executed': True}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({'output': str(a.output), 'batch_size': a.batch_size,
                      'verdict': result['verdict'], 'reference_ai': TARGET_AI.get(a.batch_size)}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
