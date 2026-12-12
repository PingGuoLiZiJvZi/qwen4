#!/usr/bin/env python3
"""CPU-only main-graph cost ledger from exported kernel_details.csv files.

Keep opaque SuperKernels whole. Time categories are disjoint assignments of
visible device tasks, not an additive critical path across overlapping engines.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

try:
    from . import analyze
    from .compare_profiles import is_peer_publish, is_peer_sum
except ImportError:
    import analyze
    from compare_profiles import is_peer_publish, is_peer_sum


def family(name):
    if name.startswith('sk_'):
        ops = re.findall(r'(?:start_static_kernel_|end_static_kernel_)(.*?)(?=_[0-9a-f]{64})', name)
        return 'SuperKernel[' + ' -> '.join(ops) + ']' if ops else name
    return re.sub(r'hcom_(all\w+)__.*', r'hcom_\1', name)


def classify(row):
    name = row['name']
    shapes = (row.get('input_shapes') or '').strip('"')
    if name.startswith(('r113_joint_expert_gate_nz_', 'r113_joint_expert_down_nz_')):
        return 'MoE_joint_routed_shared_projections'
    if name.startswith('qwen4_moe_complete_tail_'):
        return 'MoE_complete_routed_shared_tail'
    if name.startswith('qwen4_gdn_input_pair_21_'):
        return 'GDN_joint_input_projections'
    if name.startswith('single_token_balanced_dense_gemv_'):
        return 'GDN_dense_projections'
    if name.startswith(('qwen4_gbsa_owned_provider_', 'small_query_gbsa_owned_')):
        return 'QSA_GBSA'
    if name.startswith('qwen4_decode_scores_'):
        return 'QSA_indexer_LI'
    if name.startswith(('qsa_selection_native_', 'qsa_independent_rows_tail_',
                        '_pack_qsa_group_indices_kernel',
                        '_prepare_qsa_gbsa_rows_kernel')):
        return 'QSA_selection_and_prepared_rows'
    if name.startswith(('qwen4_main_prepare_', 'qwen4_decode_norm_',
                        'qwen4_independent_batch_main_prepare_',
                        'qwen4_decode_indexer_norm_rows_')):
        return 'QSA_norm_rope_pack_store'
    if 'TextGatedResidual' in name and 'GroupedMatmul' in name:
        return 'HC_MoE_joint_opaque_SK'
    if 'TextGatedResidual' in name:
        return 'HC_native_opaque_TextGR'
    if '_hc_' in name or '_grouped_gemma_rmsnorm' in name:
        return 'HC_vector'
    if 'Matmul' in name and (re.match(r'\d+,8192;', shapes) or re.match(r'\d+,256;512,16,16,16', shapes)):
        return 'HC_down_up_projection'
    if is_peer_publish(name) or is_peer_sum(name) or name.startswith('hcom_allReduce'):
        return 'TP_SUM_tasks'
    if 'm3_shared_gate_tail' in name or name.startswith('b8_shared_gate_tail_32_'):
        return 'MoE_shared_gate_tail'
    if 'GroupedMatmul' in name or 'MoeGating' in name or 'sparse_expert' in name or 'sparse_group' in name:
        return 'MoE_route_experts_opaque_SK'
    if name.startswith('independent_rows_unpermute_') or any(s in name for s in ('MoeToken', 'MoeInit', 'single_token_combine')):
        return 'MoE_routed_combine_permute'
    if 'SwiGlu' in name:
        return 'MoE_shared_SwiGLU'
    if 'Matmul' in name and (re.match(r'\d+,2048;512,2048', shapes) or re.match(r'\d+,256;2048,256', shapes)):
        return 'MoE_shared_expert_projections'
    if 'Matmul' in name and re.match(r'\d+,2048;1,2048', shapes):
        return 'MoE_shared_gate_legacy_projection'
    if name.startswith('aclnnAbs_') or ('CastAiCore' in name and re.match(r'\d+,8$', shapes)):
        return 'MoE_routing_support'
    if 'small_query_dense_' in name or ('Matmul' in name and re.match(r'\d+,2048;128,(?:384|128),16,16', shapes)):
        return 'GDN_dense_projections'
    if any(s in name for s in ('CausalConv1d', 'RecurrentGatedDeltaRule', 'gdn_', 'GDN', '_layer_norm_')):
        return 'GDN_conv_recurrent_norm_prepare'
    if 'Matmul' in name and re.match(r'\d+,2048;32,2048', shapes):
        return 'GDN_conv_recurrent_norm_prepare'
    if 'GenericBlockSparseAttention' in name:
        return 'QSA_GBSA'
    if 'LightningIndexer' in name or 'decode_indexer_scores' in name:
        return 'QSA_indexer_LI'
    if any(s in name for s in ('_qsa_', '_triton_mrope', 'GemmaRmsNorm')):
        return 'QSA_norm_rope_pack_store'
    if 'SliceAiCore' in name and (re.match(r'\d+,9,512;', shapes) or re.match(r'3,\d+,64;', shapes) or re.match(r'\d+,4608;', shapes)):
        return 'QSA_norm_rope_pack_store'
    if 'Matmul' in name or 'MatMulV3' in name:
        return 'dense_other_projection'
    if '_ple_' in name or name == '_lookup':
        return 'PLE'
    return 'other_visible_tasks'


def main_ledger(path):
    rows = analyze.load_kernels(path)
    graphs = analyze.graph_replays(rows)
    if not graphs:
        raise ValueError(f'No repeated complete main graph in {path}')
    graph = graphs[0]
    cycles = graph['cycles'][1:-1]
    if not cycles:
        raise ValueError(f'No steady full periods after first in {path}')
    categories, ops, periods = defaultdict(list), defaultdict(list), []
    for cycle in cycles:
        tasks = [r for r in rows if cycle['start_us'] <= r['start_us'] < cycle['end_us']]
        categorized = defaultdict(list)
        for row in tasks:
            categorized[classify(row)].append(row)
            label = family(row['name'])
            # Distinguish matrix work by its real shape. Other opaque operator
            # inputs may contain runtime addresses, so do not group by those.
            shape = row.get('input_shapes') if ('Matmul' in row['name'] and not row['name'].startswith('sk_')) else None
            ops[(classify(row), label, shape)].append(row)
        task_union = analyze.interval_union_us([(r['start_us'], r['end_us']) for r in tasks])
        cursor, gaps = cycle['start_us'], []
        previous = None
        for row in sorted(tasks, key=lambda r: (r['start_us'], r['end_us'])):
            if row['start_us'] > cursor:
                gaps.append({'duration_us':row['start_us'] - cursor,
                             'previous':family(previous['name']) if previous else None,
                             'next':family(row['name']), 'next_start_us':row['start_us']})
            if row['end_us'] >= cursor:
                cursor, previous = row['end_us'], row
        for name, rs in categorized.items():
            categories[name].append({'count':len(rs), 'sum_us':sum(r['duration_us'] for r in rs),
                                    'union_us':analyze.interval_union_us([(r['start_us'], r['end_us']) for r in rs])})
        periods.append({'occurrence':cycle['occurrence'], 'start_us':cycle['start_us'],
                        'forward_wall_ms':cycle['forward_span_ms'], 'task_union_ms':task_union/1000,
                        'uncovered_ms':cycle['forward_span_ms'] - task_union/1000,
                        'largest_gaps':sorted(gaps, key=lambda x:x['duration_us'], reverse=True)[:10]})
    n = len(cycles)
    cat_summary = {}
    for name, values in categories.items():
        # Missing categories in a period count as zero; all output fields are per
        # complete real decode step, never divided by padded request count.
        cat_summary[name] = {'tasks_per_step':sum(x['count'] for x in values)/n,
                             'kernel_sum_ms_per_step':sum(x['sum_us'] for x in values)/n/1000,
                             'kernel_union_ms_per_step':sum(x['union_us'] for x in values)/n/1000}
    operators = [{'category':cat,'operator':name,'input_shapes':shape,
                  'calls_per_step':len(rs)/n,
                  'kernel_sum_ms_per_step':sum(r['duration_us'] for r in rs)/n/1000,
                  'per_call_us':analyze.summary([r['duration_us'] for r in rs]),
                  'source_name_example':rs[0]['name']}
                 for (cat,name,shape),rs in ops.items()]
    return {'csv':str(path), 'device':graph['device'],'main_model_id':graph['model_id'],
            'steady_period_count':n, 'categories':cat_summary,
            'wall_and_coverage':{key:analyze.summary([x[key] for x in periods]) for key in
                                  ('forward_wall_ms','task_union_ms','uncovered_ms')},
            'top_by_total_time':sorted(operators,key=lambda x:x['kernel_sum_ms_per_step'],reverse=True),
            'top_by_call_count':sorted(operators,key=lambda x:x['calls_per_step'],reverse=True),
            'periods':periods,
            'scope':'All device tasks within main forward time envelope, including other/dynamic ModelIDs. First profiled period excluded. Device task sums can overlap; uncovered main time is measured by union, not sum. Opaque SKs not split into invented suboperator times.'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv)
    result={'ranks':[main_ledger(path) for path in a.csv]}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(str(a.output))

if __name__=='__main__':main()
