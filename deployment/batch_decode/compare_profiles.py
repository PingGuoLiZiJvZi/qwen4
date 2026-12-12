#!/usr/bin/env python3
"""Read-only CPU comparison of two already parsed, matched batch traces."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

try:
    from . import analyze
except ImportError:
    import analyze


def is_peer_publish(name):
    return name in ('_publish_kernel', '_publish_tiled_kernel')


def is_peer_sum(name):
    return name in ('_sum_kernel', '_sum_tiled_kernel')


def category(row):
    name, shapes = row['name'], row.get('input_shapes') or ''
    if 'TextGatedResidual' in name and 'GroupedMatmul' in name: return 'HC_MoE_joint_fused_SuperKernel'
    if 'TextGatedResidual' in name: return 'HC_native_TextGatedResidual'
    if '_hc_' in name or '_grouped_gemma_rmsnorm' in name: return 'HC_vector'
    if 'Matmul' in name and (re.search(r'"?\d+,8192;',shapes) or re.search(r'"?\d+,256;512,16,16,16',shapes)):
        return 'HC_NZ_down_up_matmul'
    if 'small_query_dense_' in name: return 'GDN_2048_to_6144_projection'
    if 'Matmul' in name and re.search(r'"?\d+,2048;128,384,16,16',shapes): return 'GDN_2048_to_6144_projection'
    if 'm3_shared_gate_tail' in name: return 'shared_gate_tail_native'
    if 'Matmul' in name and re.search(r'"?\d+,2048;1,2048',shapes): return 'shared_gate_tail_legacy_projection'
    if any(x.lower() in name.lower() for x in ('GroupedMatmul','MoeToken','MoeInit','sparse_groups','sparse_group','sparse_expert','SwiGlu')):
        return 'MoE_router_experts_activation_combine'
    if is_peer_publish(name) or is_peer_sum(name) or name.startswith('hcom_allReduce'): return 'TP_SUM_device_tasks'
    if any(s in name for s in ('CausalConv1d','RecurrentGatedDeltaRule','gdn_','GDN')):return 'GDN_other'
    if 'Matmul' in name or 'MatMulV3' in name:return 'other_projection_or_matmul'
    if 'GemmaRmsNorm' in name or 'RmsNorm' in name:return 'other_norm'
    return 'other'


def audit(paths):
    ranks=[]
    for path in paths:
        rows=analyze.load_kernels(path)
        graph=analyze.graph_replays(rows)[0]
        cycles=[]
        for left,right in zip(graph['cycles'],graph['cycles'][1:]):
            tasks=[r for r in rows if left['start_us']<=r['start_us']<left['end_us']]
            grouped=defaultdict(list)
            for r in tasks:grouped[category(r)].append(r)
            pubs=[r for r in tasks if is_peer_publish(r['name'])]
            sums=[r for r in tasks if is_peer_sum(r['name'])]
            comm=(pubs or [r for r in tasks if r['name'].startswith('hcom_allReduce')])[0]
            previous=max((r for r in tasks if r['end_us']<=comm['start_us']),key=lambda r:r['end_us'])
            cycles.append({'occurrence':left['occurrence'],'start_us':left['start_us'],
                'forward_wall_ms':left['forward_span_ms'],'full_device_cadence_ms':(right['start_us']-left['start_us'])/1000,
                'all_task_union_ms':analyze.interval_union_us([(r['start_us'],r['end_us']) for r in tasks])/1000,
                'first_comm_start_us':comm['start_us'],'first_comm_end_us':comm['end_us'],
                'pre_first_comm_gap_us':comm['start_us']-previous['end_us'],
                'first_comm_previous_task':previous['name'],
                'categories':{name:{'task_count':len(v),'task_sum_ms':sum(r['duration_us'] for r in v)/1000,
                    'task_union_ms':analyze.interval_union_us([(r['start_us'],r['end_us']) for r in v])/1000} for name,v in grouped.items()},
                'peer_pair_envelope_ms':sum(s['end_us']-p['start_us'] for p,s in zip(pubs,sums))/1000})
        steady=cycles[1:]
        keys=sorted({key for cycle in steady for key in cycle['categories']})
        joint_keys={'HC_MoE_joint_fused_SuperKernel','HC_native_TextGatedResidual','HC_vector','HC_NZ_down_up_matmul','MoE_router_experts_activation_combine'}
        joint=analyze.summary([sum(cycle['categories'].get(key,{}).get('task_sum_ms',0) for key in joint_keys) for cycle in steady])
        stats={key:{field:analyze.summary([cycle['categories'].get(key,{}).get(field,0) for cycle in steady])
                    for field in ('task_count','task_sum_ms','task_union_ms')} for key in keys}
        ranks.append({'device':graph['device'],'model_id':graph['model_id'],'csv':str(path),
            'cycles':cycles,'steady_categories':stats,'HC_MoE_combined_scope_kernel_sum_ms':joint,
            'steady':{name:analyze.summary([cycle[name] for cycle in steady]) for name in
                ('forward_wall_ms','full_device_cadence_ms','all_task_union_ms','pre_first_comm_gap_us','peer_pair_envelope_ms')}})
    ranks.sort(key=lambda r:int(r['device']))
    cross=[{'occurrence':a['occurrence'],'rank1_minus_rank0_main_start_us':b['start_us']-a['start_us'],
            'ranks_pre_first_comm_gap_us':[a['pre_first_comm_gap_us'],b['pre_first_comm_gap_us']],
            'rank1_minus_rank0_first_comm_start_us':b['first_comm_start_us']-a['first_comm_start_us'],
            'rank1_minus_rank0_first_comm_end_us':b['first_comm_end_us']-a['first_comm_end_us']}
           for a,b in zip(ranks[0]['cycles'],ranks[1]['cycles'])] if len(ranks)==2 else []
    return {'ranks':ranks,'cross_rank':cross,
        'steady_rank1_minus_rank0_main_start_us':analyze.summary([x['rank1_minus_rank0_main_start_us'] for x in cross[1:]]),
        'classification_scope':'operator names + actual CSV input shapes; generated SuperKernel tasks retained as real fused device tasks; category sums may overlap across engines, union reported separately',
        'profiled_timing_not_baseline':True}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous',type=Path,action='append',required=True)
    p.add_argument('--current',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv)
    old,new=audit(a.previous),audit(a.current)
    result={'previous':old,'current':new,'paired_rank_category_delta_ms':[]}
    for before,after in zip(old['ranks'],new['ranks']):
        categories=sorted(set(before['steady_categories'])|set(after['steady_categories']))
        deltas={key:(after['steady_categories'].get(key,{}).get('task_sum_ms',{}).get('mean') or 0)-
                    (before['steady_categories'].get(key,{}).get('task_sum_ms',{}).get('mean') or 0) for key in categories}
        result['paired_rank_category_delta_ms'].append({'device':before['device'],'current_minus_previous_kernel_sum_ms':deltas})
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(a.output),'old_skew_us':old['steady_rank1_minus_rank0_main_start_us'],
                      'new_skew_us':new['steady_rank1_minus_rank0_main_start_us'],
                      'category_delta':result['paired_rank_category_delta_ms']},indent=2))


if __name__=='__main__':main()
