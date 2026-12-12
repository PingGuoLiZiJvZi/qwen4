#!/usr/bin/env python3
"""Read-only CANN/CPU attribution around exported main graph replay.

CANN graph submission is joined to TASK by connectionId and actual modelId.
CPU gaps without named ranges remain unattributed; queue wait is not charged as
host computation. No profiler or model request is launched by this tool.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3

try:
    from . import analyze
except ImportError:
    import analyze


def clipped_union_us(events, lo, hi):
    return analyze.interval_union_us([(max(lo,e['start_us']),min(hi,e['end_us']))
                                     for e in events if e['start_us'] < hi and lo < e['end_us']])


def groups(events, lo, hi):
    result=defaultdict(lambda:{'count':0,'clipped_sum_us':0})
    for e in events:
        if e['start_us'] < hi and lo < e['end_us']:
            r=result[e['name']];r['count']+=1
            r['clipped_sum_us']+=min(hi,e['end_us'])-max(lo,e['start_us'])
    return sorted(({'name':k,**v} for k,v in result.items()),key=lambda x:x['clipped_sum_us'],reverse=True)[:12]


def gaps(events, lo, hi):
    cursor,previous=lo,None
    result=[]
    for e in sorted((e for e in events if e['start_us']<hi and lo<e['end_us']),key=lambda e:(e['start_us'],e['end_us'])):
        if cursor<e['start_us']:
            result.append({'start_relative_us':cursor-lo,'duration_us':e['start_us']-cursor,
                           'previous':previous['name'] if previous else None,'next':e['name']})
        if e['end_us']>=cursor:cursor,previous=min(hi,e['end_us']),e
    if cursor<hi:result.append({'start_relative_us':cursor-lo,'duration_us':hi-cursor,'previous':previous['name'] if previous else None,'next':None})
    return sorted(result,key=lambda e:e['duration_us'],reverse=True)[:10]


def load_host(db):
    connection=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
    connection.row_factory=sqlite3.Row
    tables={r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    cann=[{'start_us':r['startNs']/1000,'end_us':r['endNs']/1000,'name':r['value'],
           'global_tid':r['globalTid'],'connection_id':r['connectionId'],'api_type':r['type'],'source':'CANN_API'}
          for r in connection.execute('SELECT a.*, s.value FROM CANN_API a JOIN STRING_IDS s ON s.id=a.name')]
    cpu=[]
    if 'PYTORCH_API' in tables:
        cpu=[{'start_us':int(r['startNs'])/1000,'end_us':int(r['endNs'])/1000,'name':r['value'],
              'global_tid':r['globalTid'],'api_type':r['type'],'source':'PYTORCH_API'}
             for r in connection.execute('SELECT a.*,s.value FROM PYTORCH_API a JOIN STRING_IDS s ON s.id=a.name WHERE a.type=50001')]
    launches=[]
    sql="""SELECT a.startNs,a.endNs,a.globalTid,a.connectionId,t.modelId,
                  min(t.startNs) AS deviceStartNs,max(t.endNs) AS deviceEndNs
           FROM CANN_API a JOIN STRING_IDS s ON s.id=a.name
           JOIN TASK t ON t.connectionId=a.connectionId
           WHERE s.value='aclmdlRIExecuteAsync' AND t.modelId!=4294967295
           GROUP BY a.connectionId,t.modelId ORDER BY a.startNs"""
    for r in connection.execute(sql):
        launches.append({'start_us':r['startNs']/1000,'end_us':r['endNs']/1000,
                         'global_tid':r['globalTid'],'connection_id':r['connectionId'],'model_id':str(r['modelId']),
                         'task_anchor_start_us':r['deviceStartNs']/1000,'task_anchor_end_us':r['deviceEndNs']/1000})
    connection.close()
    return cann,cpu,launches


def rank_report(directory):
    directory=Path(directory)
    output=directory/'ASCEND_PROFILER_OUTPUT' if (directory/'ASCEND_PROFILER_OUTPUT').is_dir() else directory
    dbs=list(output.glob('ascend_pytorch_profiler_*.db'))
    if len(dbs)!=1:raise ValueError(f'Need exactly one profiler DB in {output}')
    rows=analyze.load_kernels(output/'kernel_details.csv');graph=analyze.graph_replays(rows)[0]
    cann,cpu,launches=load_host(dbs[0]);main=[e for e in launches if e['model_id']==graph['model_id']]
    if len(main)!=len(graph['cycles']):raise ValueError('Main graph API count differs from complete CSV replay anchor count; ordinal matching rejected')
    cycle_reports=[]
    for i,(cycle,launch) in enumerate(zip(graph['cycles'],main)):
        record={'occurrence':i,'device_start_us':cycle['start_us'],'device_forward_end_us':cycle['end_us'],
                'main_api_start_us':launch['start_us'],'main_api_end_us':launch['end_us'],
                'main_api_duration_us':launch['end_us']-launch['start_us'],
                'api_return_to_device_start_us':cycle['start_us']-launch['end_us'],
                'TASK_marker_minus_csv_main_start_us':launch['task_anchor_start_us']-cycle['start_us']}
        if i:
            previous=graph['cycles'][i-1]
            sampled=[r for r in rows if previous['end_us']<=r['start_us']<cycle['start_us'] and r['name']=='postprocess_mamba_fused_kernel']
            if len(sampled)==1:
                lo,hi=sampled[0]['end_us'],cycle['start_us'];tid=launch['global_tid']
                main_cann=[e for e in cann if e['global_tid']==tid]
                main_cpu=[e for e in cpu if e['global_tid']==tid]
                active=main_cann+main_cpu
                record['preparation_device_wall_ms']=(hi-lo)/1000
                record['preparation_start_us']=lo
                record['main_thread_visible_cpu_or_cann_union_ms']=clipped_union_us(active,lo,hi)/1000
                record['main_thread_uninstrumented_ms']=(hi-lo-clipped_union_us(active,lo,hi))/1000
                record['main_thread_CPU_op_union_ms']=clipped_union_us(main_cpu,lo,hi)/1000
                record['main_thread_CANN_api_union_ms']=clipped_union_us(main_cann,lo,hi)/1000
                record['top_CPU_ops']=groups(main_cpu,lo,hi)
                record['top_CANN_apis']=groups(main_cann,lo,hi)
                record['unattributed_main_thread_gaps']=gaps(active,lo,hi)
                # API starts may precede this device window when submission is
                # ahead of execution. Preserve that fact instead of allocating
                # an earlier call's work to a later preparation gap.
                children=[e for e in launches if e['model_id']!=graph['model_id'] and main[i-1]['start_us']<e['start_us']<launch['start_us']]
                record['child_replay_submissions']=[{'model_id':e['model_id'],'relative_to_preparation_start_us':e['start_us']-lo,
                       'host_duration_us':e['end_us']-e['start_us'],'API_return_to_anchor_start_us':e['task_anchor_start_us']-e['end_us']} for e in children]
                record['host_main_submit_relative_to_device_prep_end_us']=launch['start_us']-hi
                # These named operations are adjacent to Python bank admission
                # in the source, but the interval also includes uninstrumented
                # calls. Report as brackets, not exact function self time.
                brackets=[]
                for name in ('_graph_state_kernel','_prepare_ngram_context_kernel'):
                    prior=[e for e in main_cpu if e['name']==name and main[i-1]['start_us']<e['start_us']<launch['start_us']]
                    if prior:
                        before=max(prior,key=lambda e:e['end_us'])
                        after=[e for e in children if e['start_us']>=before['end_us']]
                        if after:
                            after=min(after,key=lambda e:e['start_us'])
                            brackets.append({'after_CPU_op':name,'before_child_model_id':after['model_id'],
                                             'wall_us':after['start_us']-before['end_us'],
                                             'scope':'bracket includes Python glue/validation and any uninstrumented work; not exact function self time'})
                record['source_brackets']=brackets
        cycle_reports.append(record)
    prep=[r for r in cycle_reports[2:] if 'preparation_device_wall_ms' in r]
    return {'directory':str(directory),'database':str(dbs[0]),'device':graph['device'],'main_model_id':graph['model_id'],
            'main_replays':len(main),'CPU_op_events_available':bool(cpu),'cycles':cycle_reports,
            'steady_excluding_first_transition':{key:analyze.summary([r[key] for r in prep]) for key in
                 ('preparation_device_wall_ms','main_thread_visible_cpu_or_cann_union_ms','main_thread_uninstrumented_ms',
                  'main_thread_CPU_op_union_ms','main_thread_CANN_api_union_ms','main_api_duration_us','api_return_to_device_start_us')},
            'limitations':['CPU op and CANN event sums are nested; use union for visible coverage.',
                           'Uninstrumented main-thread time is not proven pure Python self time or idle; no Python function ranges/stacks were collected.',
                           'Large API-return-to-device delay can be a queued predecessor dependency; not a long graph API call.',
                           'Profiler affects host scheduling. Compare with unprofiled full-step baseline separately.']}


def report(directories):
    ranks=sorted((rank_report(p) for p in directories),key=lambda r:int(r['device']))
    cross=[]
    if len(ranks)==2:
        for a,b in zip(ranks[0]['cycles'],ranks[1]['cycles']):
            cross.append({'occurrence':a['occurrence'],'rank1_minus_rank0_device_start_us':b['device_start_us']-a['device_start_us'],
                         'rank1_minus_rank0_main_API_entry_us':b['main_api_start_us']-a['main_api_start_us'],
                         'rank1_minus_rank0_main_API_return_us':b['main_api_end_us']-a['main_api_end_us'],
                         'rank_API_return_to_device_start_us':[a['api_return_to_device_start_us'],b['api_return_to_device_start_us']]})
    return {'ranks':ranks,'cross_rank':cross,'no_device_service_or_HTTP_commands_executed':True}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    result=report(args.trace)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'ranks':[{k:r[k] for k in ('device','main_replays','CPU_op_events_available','steady_excluding_first_transition')}for r in result['ranks']]},indent=2))

if __name__=='__main__':main()
