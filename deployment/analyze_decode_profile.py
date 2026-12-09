"""Summarize Ascend decode trace CSVs without double-counting TP ranks."""
import collections,csv,json,pathlib
root=pathlib.Path(__file__).resolve().parent/'profiles';result={'capture_steps':8,'ranks':[]}
client=json.loads((root/'client-results.json').read_text());result['baseline']=client['baseline']
for folder in sorted((root/'trace').glob('*ascend_pt')):
 p=folder/'ASCEND_PROFILER_OUTPUT'
 rank=0 if 'rank0_' in folder.name else 1
 step=next(csv.DictReader((p/'step_trace_time.csv').open()))
 kernels=list(csv.DictReader((p/'kernel_details.csv').open()))
 groups=collections.defaultdict(lambda:{'count':0,'total_us':0})
 for r in kernels:
  groups[r['Type']]['count']+=1;groups[r['Type']]['total_us']+=float(r['Duration(us)'])
 assert groups['GroupedMatmul']['count']==640, 'Expected 8 decode steps x 40 layers x 2 GMMs'
 comm=json.loads((p/'communication.json').read_text())['step']['collective'];tot=collections.Counter()
 for name,v in comm.items():
  if name=='Total Op Info':continue
  for key in ('Elapse Time(ms)','Transit Time(ms)','Wait Time(ms)','Synchronization Time(ms)','Idle Time(ms)'):
   tot[key]+=v.get('Communication Time Info',{}).get(key,0)
 host=collections.defaultdict(lambda:{'count':0,'self_us':0})
 for row in csv.DictReader((p/'operator_details.csv').open()):
  host[row['Name']]['count']+=1;host[row['Name']]['self_us']+=float(row['Host Self Duration(us)'])
 lookup=[r for r in kernels if r['Type']=='_lookup']
 record={
  'rank':rank,'source_dir':str(p),'stage_ms_per_token':float(step['Stage'])/8000,
  'compute_ms_per_token':float(step['Computing'])/8000,
  'communication_ms_per_token':float(step['Communication(Not Overlapped)'])/8000,
  'free_ms_per_token':float(step['Free'])/8000,
  'overlap_ms_per_token':float(step['Overlapped'])/8000,
  'device_tasks_per_token':len(kernels)/8,
  'collectives_per_token':sum(g['count'] for k,g in groups.items() if k.startswith('hcom_'))/8,
  'comm_timing_ms_per_token':{k:v/8 for k,v in tot.items()},
  'engram_lookup_count':len(lookup),'engram_lookup_us_per_token':sum(float(r['Duration(us)']) for r in lookup)/8,
  'kernel_groups':{k:{'calls_per_token':v['count']/8,'ms_per_token':v['total_us']/8000} for k,v in sorted(groups.items(),key=lambda x:x[1]['total_us'],reverse=True)},
  'host_self_top':{k:{'calls_per_token':v['count']/8,'ms_per_token':v['self_us']/8000} for k,v in sorted(host.items(),key=lambda x:x[1]['self_us'],reverse=True)[:30]},
 }
 result['ranks'].append(record)
(root/'decode-summary.json').write_text(json.dumps(result,indent=2))
for r in result['ranks']:
 print({k:v for k,v in r.items() if k not in ('kernel_groups','host_self_top')})
