#!/usr/bin/env python3
"""Incrementally summarize saved sweep evidence; CPU/file I/O only.

No HTTP, Docker, profiler or NPU command is executed. Parsed trace CSVs and a
fresh timestamped service-log snapshot can arrive after the client manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

try:
    from . import analyze
except ImportError:
    import analyze

WORKSPACE = Path(__file__).resolve().parents[2]


def write_json(path: Path, data):
    # Never pre-create the benchmark's reserved output directory. Its creator
    # deliberately rejects an existing path before sending any requests.
    if not path.parent.is_dir():
        raise FileNotFoundError(f'analysis output directory must already exist: {path.parent}')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def token_comparison(case: dict, reference: dict | None) -> dict:
    if not reference:
        return {'available': False}
    prior = {row['request_index']: row for row in reference.get('requests', [])}
    checks = []
    for row in case.get('requests', []):
        old = prior.get(row['request_index'])
        new_ids = row.get('output_token_ids')
        old_ids = old.get('output_token_ids') if old else None
        if new_ids is None or old_ids is None:
            checks.append({'request_index': row['request_index'], 'available': False})
            continue
        first = next((i for i, (a, b) in enumerate(zip(new_ids, old_ids)) if a != b), None)
        if first is None and len(new_ids) != len(old_ids):
            first = min(len(new_ids), len(old_ids))
        checks.append({'request_index': row['request_index'], 'available': True,
                       'exact_match': first is None, 'first_difference_zero_based': first,
                       'current_tokens': len(new_ids), 'reference_tokens': len(old_ids),
                       'current_token_at_first_difference': new_ids[first] if first is not None and first < len(new_ids) else None,
                       'reference_token_at_first_difference': old_ids[first] if first is not None and first < len(old_ids) else None})
    return {'available': bool(checks) and all(row['available'] for row in checks),
            'exact_matching_requests': sum(row.get('exact_match', False) for row in checks),
            'compared_requests': len(checks),
            'all_exact_match': all(row.get('exact_match', False) for row in checks) if checks else None,
            'scope': 'saved output token IDs at matched batch/request index; this is a comparison, not a numerical-tolerance verdict',
            'requests': checks}


def compact_iteration(proof: dict) -> dict:
    return {key: value for key, value in proof.items() if key not in ('matching_records', 'varying_or_prefill_records')} | {
        'varying_or_prefill_record_count': len(proof.get('varying_or_prefill_records', []))}


def child_graph_evidence(trace: dict, rows: list[dict]) -> list[dict]:
    """Report observed graph content; Model ID alone does not name a child."""
    main = {d['device']: (d.get('primary_graph') or {}).get('model_id') for d in trace['devices']}
    result = []
    for graph in trace['graph_candidates']:
        tasks = [r for r in rows if r['device'] == graph['device'] and r['model_id'] == graph['model_id']]
        names = Counter(row['name'] for row in tasks)
        result.append({'device': graph['device'], 'model_id': graph['model_id'],
            'is_selected_main_forward': graph['model_id'] == main.get(graph['device']),
            'replay_count': graph['replay_count'], 'complete_replays': graph['complete_replays'],
            'stable_complete_task_sequence': graph['stable_complete_task_sequence'],
            'device_span_ms': graph['graph_forward_device_span_ms'],
            'distinct_task_names': dict(names),
            'identity_scope': 'captured Model ID with repeated task identity; inspect actual operator names before assigning embedding/QSA/RoPE labels'})
    return result


def phase_split(rows: list[dict], graph: dict, allowed_periods: list[dict]) -> dict:
    allowed = {(p['start_us'], p['end_us']) for p in allowed_periods}
    periods = []
    for left, right in zip(graph['cycles'], graph['cycles'][1:]):
        lo, end, hi = left['start_us'], left['end_us'], right['start_us']
        if (lo, hi) not in allowed:
            continue
        outside = [r for r in rows if end <= r['start_us'] < hi]
        transpose = [r for r in outside if 'Transpose' in r['name']]
        tail = [r for r in outside if r['name'] == 'postprocess_mamba_fused_kernel']
        period = {'start_us': lo, 'end_us': hi, 'forward_graph_wall_ms': (end-lo)/1000,
                  'complete_device_cadence_ms': (hi-lo)/1000, 'post_forward_wall_ms': (hi-end)/1000}
        if len(transpose) == len(tail) == 1 and transpose[0]['end_us'] <= tail[0]['end_us']:
            marks = [('head_input_projection_tp_gather_transpose', end, transpose[0]['end_us']),
                     ('sampling_and_postprocess', transpose[0]['end_us'], tail[0]['end_us']),
                     ('next_step_metadata_embedding_preparation', tail[0]['end_us'], hi)]
            phases = []
            for name, start, stop in marks:
                tasks = [r for r in outside if start <= r['start_us'] < stop]
                phases.append({'name': name, 'wall_ms': (stop-start)/1000,
                    'task_union_ms': analyze.interval_union_us([(r['start_us'], min(r['end_us'],stop)) for r in tasks])/1000,
                    'task_sum_ms': sum(r['duration_us'] for r in tasks)/1000,
                    'top_tasks': analyze._task_groups(tasks)[:10]})
            period['phases'] = phases
        else:
            period['phase_split_unavailable'] = 'head-transpose / postprocess-mamba boundaries were not uniquely observed; no phase attribution guessed'
        periods.append(period)
    summaries = {}
    for name, subset in (('all_complete_periods', periods), ('after_first_profiled_period', periods[1:])):
        if not subset: continue
        report = {field: analyze.summary([r[field] for r in subset]) for field in (
            'complete_device_cadence_ms', 'forward_graph_wall_ms', 'post_forward_wall_ms')}
        if all('phases' in r for r in subset):
            report['phase_wall_ms'] = {subset[0]['phases'][i]['name']: analyze.summary([r['phases'][i]['wall_ms'] for r in subset]) for i in range(3)}
        summaries[name] = report
    return {'summaries': summaries, 'periods': periods}


def summarize(manifest: dict, log: str, *, reference: dict | None = None,
              trace_root: Path | None = None, work: dict | None = None,
              expected_container_prefix: str | None = None) -> dict:
    identity = manifest.get('service_info') or {}
    if expected_container_prefix and not str(identity.get('container_id', '')).startswith(expected_container_prefix):
        raise ValueError('manifest belongs to a different service container epoch')
    tables, iterations = analyze.parse_dispatch_tables(log), analyze.parse_iteration_logs(log)
    captures = (manifest.get('plan') or {}).get('capture_sizes', list(analyze.DEFAULT_BATCHES))
    mtp_off = (manifest.get('service_contract') or {}).get('mtp_enabled') is False
    result = {'updated_at_utc': datetime.now(timezone.utc).isoformat(),
        'sweep_status': manifest.get('status'), 'completed_cases': len(manifest.get('runs', [])),
        'container_id': identity.get('container_id'), 'started_at': identity.get('started_at'), 'pid': identity.get('pid'),
        'mtp_off_proven': mtp_off, 'service_log_sha256': hashlib.sha256(log.encode()).hexdigest(),
        'primary_scope': 'unprofiled ~4K all-request client progress includes metadata, forward, LM head, sampling, scheduling and delivery',
        'native_timer_scope': 'output worker event before execute_model through after sample_tokens; excludes gaps between calls and asynchronous log time is not interval boundary',
        'startup_child_registration_directly_logged': False,
        'startup_child_registration_note': 'current child-bank implementation has no dedicated registration/hit log; native main-graph stats do not prove child replay. Independent repeated child Model IDs/operators provide profile evidence.',
        'native_timer_records_in_supplied_log': len(iterations),
        'native_elapsed_records_in_supplied_log': sum(row['elapsed_ms'] is not None for row in iterations),
        'full_runtime_dispatch_coverage': analyze.dispatch_coverage(tables, captures),
        'batches': [], 'no_device_or_service_commands_executed': True}
    complete = [c for c in manifest.get('runs', []) if c.get('status') == 'complete']
    ref_cases = (reference or {}).get('runs', [])
    for batch in (manifest.get('plan') or {}).get('batch_sizes', list(analyze.DEFAULT_BATCHES)):
        cases = [c for c in complete if c['requested_batch_size'] == batch]
        hots = [c for c in cases if c.get('phase') == 'hot']
        if not hots: continue
        # All requested repeats are retained; first repeat matches the prior baseline.
        hot = min(hots, key=lambda c: c.get('repeat', 1))
        prior = next((c for c in ref_cases if c.get('requested_batch_size') == batch and c.get('phase') == 'hot' and c.get('repeat',1) == hot.get('repeat',1)), None)
        win = hot.get('near_4k_decode_window') or {}
        full_win = (hot.get('common_full_decode_window') or {}).get('window_wall_ns_approx')
        dispatch = analyze.dispatch_evidence(tables, full_win, batch, captures, 10.)
        timing = analyze.iteration_evidence(iterations, win.get('window_wall_ns_approx'), batch, .1)
        per_tps = win.get('mean_per_request_decode_tokens_per_s')
        step = 1000/per_tps if per_tps else None
        previous_win = (prior or {}).get('near_4k_decode_window') or {}
        old_tps = previous_win.get('mean_per_request_decode_tokens_per_s')
        previous_step = 1000/old_tps if old_tps else None
        current_prompts, old_prompts = manifest.get('prompts'), (reference or {}).get('prompts')
        matched_prompts = (current_prompts[:batch] == old_prompts[:batch]) if current_prompts and old_prompts else None
        reqs = hot.get('requests', [])
        row = {'batch': batch, 'hot_case_key': hot['key'], 'completed_hot_runs': len(hots),
            'completed_phases': [c['phase'] for c in cases], 'complete_requests': len(reqs),
            'all_prompt_tokens_4096': bool(reqs) and all((r.get('usage') or {}).get('prompt_tokens') == 4096 for r in reqs),
            'all_outputs_exactly_4096': bool(reqs) and all(r.get('received_tokens') == 4096 and (r.get('usage') or {}).get('completion_tokens') == 4096 for r in reqs),
            'near4k_context_tokens': [win.get('context_tokens_min'), win.get('context_tokens_max')],
            'near4k_context_eligible': win.get('eligible_for_near_4k_reference') is True,
            'full_step_client_ms': step, 'per_request_decode_tps': per_tps,
            'aggregate_decode_tps': win.get('aggregate_decode_tokens_per_s'),
            'per_request_window': win.get('per_request'),
            'reference_prompts_exact_by_token_ids': matched_prompts,
            'reference_full_step_client_ms': previous_step,
            'full_step_client_change_ms': step-previous_step if step and previous_step else None,
            'full_step_client_speedup_ratio': previous_step/step if step and previous_step else None,
            'target_full_step_ms': analyze.TARGET_STEP_MS.get(batch),
            'dispatch_evidence': dispatch, 'native_near4k_timing': compact_iteration(timing),
            'native_elapsed_active_in_near4k_window': timing['full_decode_iteration_device_ms']['count'] > 0,
            'verdict': analyze.verdict(batch, mtp_off, None, dispatch, None, hot, timing, hot),
            'saved_token_comparison': token_comparison(hot, prior)}
        timed = timing['full_decode_iteration_device_ms']['mean']
        row['native_worker_mean_vs_client_step_ms'] = timed-step if timed is not None and step else None
        prof = next((c for c in cases if c.get('phase') == 'profiled'), None)
        if prof:
            dirs = sorted(trace_root.glob(prof['key']+'*_ascend_pt')) if trace_root else []
            csvs = [d/'ASCEND_PROFILER_OUTPUT/kernel_details.csv' for d in dirs]
            row['profile_case_key'] = prof['key']
            row['trace_directories'] = list(map(str, dirs))
            row['missing_parsed_kernel_csvs'] = [str(p) for p in csvs if not os.access(p,os.R_OK)]
            row['offline_parse_command_if_needed'] = ['sudo','-n','docker','exec','qwen4-bf16-tp2','python3','/deployment/analyze_npu_trace.py',prof['key'],'--owner',f'{os.getuid()}:{os.getgid()}']
            row['offline_parse_command_executed_by_this_tool'] = False
            if csvs and not row['missing_parsed_kernel_csvs']:
                kernels = [r for p in csvs for r in analyze.load_kernels(p)]
                trace = analyze.trace_summary(sorted(kernels, key=lambda r:(r['start_us'],r['csv_row'])))
                trace = analyze.bound_trace_to_client_window(trace, prof['near_4k_decode_window'].get('window_wall_ns_approx'))
                ranks = []
                for device in trace['devices']:
                    primary = device.get('primary_graph')
                    ranks.append({'device': device['device'], 'main_graph': primary,
                        'full_cadence_near4k_ms': device.get('full_decode_device_cadence_ms'),
                        'phase_split': phase_split([r for r in kernels if r['device']==device['device']], primary, device.get('periods',[])) if primary else None})
                row['profile_ranks'] = ranks
                row['captured_graph_replay_evidence'] = child_graph_evidence(trace, kernels)
                row['profile_context_tokens'] = [prof['near_4k_decode_window'].get('context_tokens_min'),prof['near_4k_decode_window'].get('context_tokens_max')]
                row['profile_task_count'] = len(kernels)
                row['profile_has_stable_complete_main_on_all_observed_ranks'] = bool(ranks) and len(ranks)==2 and all(
                    r['main_graph'] and r['main_graph']['stable_complete_task_sequence'] and r['main_graph']['complete_replays']>=2 for r in ranks)
        hardware = next((c for c in cases if c.get('phase')=='hardware_profiled' and c.get('hbm_summary_file')),None)
        if hardware and Path(hardware['hbm_summary_file']).exists():
            hbm=json.loads(Path(hardware['hbm_summary_file']).read_text())
            hbmit=analyze.iteration_evidence(iterations,hbm.get('window_wall_ns'),batch,.1)
            ai=analyze.intensity_report(batch,work,None,hbm).get('measured_physical_hbm')
            row.update(hardware_window_context_tokens=[hbm.get('context_tokens_min'),hbm.get('context_tokens_max')],
                hbm_native_batch_evidence=compact_iteration(hbmit),physical_hbm_ai=ai,
                hbm_native_actual_batch_and_epoch_pad_inference=bool(hbmit['actual_batch_verified'] and dispatch['verified']))
            lowers=[r['estimated_useful_flops_per_measured_hbm_byte_boundary_lower'] for r in (ai or {}).get('ranks',[]) if r['estimated_useful_flops_per_measured_hbm_byte_boundary_lower'] is not None]
            row['useful_ai_lower_both_cards_after_boundary_allowance']=min(lowers,default=None)
            row['reference_useful_ai']=analyze.TARGET_AI.get(batch)
            if lowers and row['reference_useful_ai'] is not None and row['hbm_native_actual_batch_and_epoch_pad_inference'] and hbm.get('eligible_for_near_4k_reference'):
                row['useful_ai_lower_exceeds_reference']=min(lowers)>=row['reference_useful_ai']
        result['batches'].append(row)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--service-log',type=Path,required=True)
    p.add_argument('--reference-manifest',type=Path)
    p.add_argument('--trace-root',type=Path,default=WORKSPACE/'deployment/profiles/trace')
    p.add_argument('--work-model',type=Path,default=WORKSPACE/'deployment/optimization/batch-no-mtp/work-model.json')
    p.add_argument('--expected-container-prefix')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--poll-seconds',type=float,default=10.)
    a=p.parse_args(argv)
    if not 1<=a.poll_seconds<=60:p.error('poll-seconds must be 1..60')
    output=a.output_dir or a.manifest.parent
    prior_signature=None
    cached_manifest=None
    cached_manifest_stamp=None
    reference=json.loads(a.reference_manifest.read_text()) if a.reference_manifest else None
    work=json.loads(a.work_model.read_text()) if a.work_model.exists() else None
    while True:
        if not a.manifest.exists():
            if not a.watch:p.error('manifest has not been created')
        else:
            stat=a.manifest.stat()
            stamp=(stat.st_mtime_ns,stat.st_size)
            if cached_manifest is None or stamp!=cached_manifest_stamp:
                cached_manifest=json.loads(a.manifest.read_text())
                cached_manifest_stamp=stamp
            manifest=cached_manifest
            log=a.service_log.read_text(errors='replace') if a.service_log.exists() else ''
            result=summarize(manifest,log,reference=reference,trace_root=a.trace_root,work=work,
                             expected_container_prefix=a.expected_container_prefix)
            # A parent-directory move/replacement while reading must not let
            # this observer recreate a pending benchmark output path.
            if not a.manifest.is_file() or not output.is_dir():
                if not a.watch:raise FileNotFoundError('benchmark output moved during analysis')
                time.sleep(a.poll_seconds)
                continue
            write_json(output/'incremental-summary.json',result)
            for row in result['batches']:write_json(output/f"b{row['batch']}-integrated-summary.json",row)
            brief={'sweep_status':result['sweep_status'],'completed_cases':result['completed_cases'],
                'native_elapsed_records':result['native_elapsed_records_in_supplied_log'],
                'dispatch_coverage':result['full_runtime_dispatch_coverage']['observed_actual_batches'],
                'batches':[{key:row.get(key) for key in ('batch','completed_phases','full_step_client_ms',
                    'reference_full_step_client_ms','full_step_client_speedup_ratio','target_full_step_ms',
                    'near4k_context_tokens','native_elapsed_active_in_near4k_window',
                    'native_worker_mean_vs_client_step_ms','profile_has_stable_complete_main_on_all_observed_ranks',
                    'useful_ai_lower_both_cards_after_boundary_allowance')} | {
                    'production_target_met':row['verdict']['production_target_met'],
                    'dispatch_verified':row['dispatch_evidence']['verified'],
                    'saved_output_tokens_all_exact':row['saved_token_comparison'].get('all_exact_match')}
                    for row in result['batches']]}
            write_json(output/'incremental-status.json',brief)
            signature=json.dumps(brief,sort_keys=True)
            if signature!=prior_signature:
                print(json.dumps(brief,ensure_ascii=False),flush=True);prior_signature=signature
            # A finished manifest can precede CPU export/log snapshots. --watch
            # therefore stays active until its owner interrupts it deliberately.
        if not a.watch:return 0
        time.sleep(a.poll_seconds)


if __name__=='__main__':sys.exit(main())
