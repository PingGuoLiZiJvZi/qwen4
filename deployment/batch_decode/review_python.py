#!/usr/bin/env python3
"""Read-only Python stack location review; sample counts never become wall time."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

try:
    from .python_stacks import sampling_health
except ImportError:
    from python_stacks import sampling_health


def category(frames):
    matches=lambda suffix,names=None:any(f.get('file','').endswith(suffix) and (names is None or f['name'] in names) for f in frames)
    if matches('/input_adapter.py',{'_tensor_storage_signature'}) or matches('/bucket_preparation_graph.py',{'_metadata_layout','_metadata_outputs','_rope_caches','_rope_outputs','<genexpr>'}) or matches('/bucket_embedding_graph.py',{'_check_storage','_bucket_for'}):
        return 'child_graph_geometry_or_lease_checks'
    if matches('/graphs.py',{'replay'}):return 'NPU_graph_replay_submission'
    if matches('/bucket_preparation_graph.py') or matches('/bucket_embedding_graph.py'):
        return 'child_graph_other_glue'
    if matches('/qsa_indexer.py',{'build','build_qsa_metadata','build_qsa_metadata_triton'}):return 'QSA_indexer_metadata_builder'
    if matches('/short_conv_attn.py') or matches('/ple_metadata.py') or matches('/mamba_attn.py') or matches('/utils.py',{'mamba_get_block_table_tensor'}):
        return 'PLE_Mamba_metadata_builder'
    if matches('/gdn_attn_builder.py'):return 'GDN_metadata_builder'
    if matches('/attn_utils.py',{'build_attn_metadata'}) or matches('/mamba_hybrid.py',{'_build_attn_metadata_for_batch','build_metadata','prepare_attn'}):
        return 'other_generic_attention_metadata'
    if any('/sampler' in f.get('file','') for f in frames):return 'sampler_Python_path'
    if matches('/model_runner.py',{'sample','sample_tokens'}):return 'sampling_head_other_or_postprocess'
    if matches('/model_state.py',{'prepare_inputs','_prepare_ngram_context','prepare_inputs_embeds'}):return 'model_state_MRoPE_PLE_or_embedding_prepare'
    if matches('/model_runner.py',{'prepare_inputs','_prepare_inputs_impl','prepare_padding_mask'}):return 'runner_generic_input_prepare'
    if matches('/shm_broadcast.py'):return 'IPC_worker_loop'
    if not any(f.get('file') and f.get('file')!='<string>' for f in frames):return 'unlocated_or_truncated_stack'
    return 'other'


def review(directory):
    directory=Path(directory)
    collector=json.loads((directory/'collector.json').read_text())
    manifest=json.loads((directory/'client-results.json').read_text())
    records=[]
    for worker in collector['workers']:
        path=directory/f'worker-{worker["worker_index"]}.json'
        document=json.loads(path.read_text());frames=document['shared']['frames']
        main=next(p for p in document['profiles'] if 'MainThread' in p.get('name',''))
        samples=[s for s in main['samples'] if s]
        locations=Counter();functions=Counter();categories=Counter();leaves=Counter()
        for sample in samples:
            current=[frames[i] for i in sample]
            categories[category(current)]+=1
            for loc in {(f.get('file'),f['name'],f.get('line')) for f in current}:locations[loc]+=1
            for loc in {(f.get('file'),f['name']) for f in current}:functions[loc]+=1
            leaf=current[-1];leaves[(leaf.get('file'),leaf['name'],leaf.get('line'))]+=1
        packed=lambda counter,limit:[{'file':k[0],'function':k[1],**({'line':k[2]} if len(k)>2 else {}),'samples':v}
                                    for k,v in counter.most_common(limit)]
        record={'worker_index':worker['worker_index'],'tp_rank':worker['tp_rank'],'host_pid':worker['host_pid'],
                'valid_nonempty_main_samples':len(samples),'main_profile_nominal_end_value':main.get('endValue'),
                'main_profile_unit':main.get('unit'),'sampling_health':sampling_health(path.with_suffix('.log').read_text()),
                'collector_envelope_seconds':(worker['collector_end_monotonic_ns']-worker['collector_start_monotonic_ns'])/1e9,
                'schedstat_delta':worker.get('schedstat_delta'),
                'exclusive_location_categories':dict(categories),'top_leaf_locations':packed(leaves,40),
                'inclusive_functions':packed(functions,len(functions)),'inclusive_locations':packed(locations,80)}
        records.append(record)
    case=manifest['runs'][0] if manifest.get('runs') else {}
    context=(case.get('python_profile') or {}).get('client_context_envelope')
    return {'directory':str(directory),'collector_requested_seconds':collector['capture_seconds'],
            'rate_hz':collector['rate_hz_per_worker'],'trigger_token_counts':collector.get('client_token_counts_at_trigger'),
            'launch_token_counts':collector.get('client_token_counts_at_launch'),'end_token_counts':collector.get('client_token_counts_at_collector_end'),
            'collector_envelope_seconds':(collector['collector_end_monotonic_ns']-collector['collector_launch_monotonic_ns'])/1e9,
            'client_context_envelope':context,'performance_acceptance_eligible':False,'workers':records,
            'limitations':['Function location evidence only. All sampling is instrumented; no sample fraction is converted into host/device wall time.',
                           'Exclusive categories assign each observed stack once; inclusive functions/locations overlap and cannot be summed.',
                           'Unreadable nonblocking stacks and collector errors can bias observations; py-spy nominal duration is not attach wall time.',
                           'schedstat counters are actual main-thread CPU/runqueue counters over the collector envelope, not per-token/per-function timers.']}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args(argv);result=review(a.directory)
    output=a.output or a.directory/'python-function-review.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(str(output))
    for worker in result['workers']:
        print(worker['worker_index'],worker['valid_nonempty_main_samples'],worker['exclusive_location_categories'])

if __name__=='__main__':main()
