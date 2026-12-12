#!/usr/bin/env python3
"""Collect B2 Python stacks during two full, matched 4096+4096 requests.

The service owner runs this diagnostic. It never changes a service or model.
Both requests must receive 64 tokens before two bounded, nonblocking py-spy
collectors attach. All client timing is instrumented and excluded from TPS
acceptance. --plan reads only local reference data and sends no requests.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

try:
    from . import benchmark, service_info
except ImportError:
    import benchmark
    import service_info

DEPLOYMENT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE = DEPLOYMENT / 'batch_decode/results/r131-baseline/client-results.json'
DEFAULT_BINARY = DEPLOYMENT / 'tools/python-profile/bin/py-spy'
INPUT_TOKENS = OUTPUT_TOKENS = 4096
BATCH = 2


def save(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def reference_prompts(path: Path) -> tuple[list[list[int]], dict]:
    raw = path.read_bytes()
    document = json.loads(raw)
    prompts = document.get('prompts')
    if not isinstance(prompts, list) or len(prompts) < 2:
        raise ValueError('reference must contain the baseline prompts array')
    prompts = prompts[:2]
    if any(not isinstance(p, list) or len(p) != INPUT_TOKENS or
           any(type(token) is not int or token < 0 for token in p) for p in prompts):
        raise ValueError('the first two reference prompts must each have exactly 4096 nonnegative integer IDs')
    if prompts[0] == prompts[1]:
        raise ValueError('B2 requires distinct baseline prompts; duplicated sequences bias routing/reuse')
    hashes = [hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts]
    if document.get('prompt_sha256', [])[:2] != hashes:
        raise ValueError('reference prompt IDs do not match its saved prompt_sha256 fingerprints')
    return prompts, {'path':str(path.resolve()),'file_sha256':hashlib.sha256(raw).hexdigest(),
                     'prompt_indices':[0,1],'prompt_sha256':hashes,
                     'scope':'exact first two saved r131 baseline prompt ID sequences; no tokenization or text reconstruction'}


def identity_equal(before: dict, after: dict):
    service_info._same_identity(before, after)


def process_identity(pid: int) -> dict:
    root = Path('/proc') / str(pid)
    raw = (root / 'stat').read_text()
    rest = raw.rsplit(') ', 1)[1].split()
    state = {'host_pid':pid,'start_time_ticks':int(rest[19]),'comm':(root/'comm').read_text().strip()}
    status = (root/'status').read_text()
    for key in ('NSpid','State','voluntary_ctxt_switches','nonvoluntary_ctxt_switches'):
        match = re.search(r'^'+re.escape(key)+r':\s*(.*)$',status,re.M)
        if match:state[key] = match.group(1).strip()
    return state


def workers(live: dict) -> list[dict]:
    text = service_info.command_text(['sudo','-n','docker','top',live['container_id'],'-eo','pid,ppid,comm,args'])
    found=[]
    for line in text.splitlines()[1:]:
        if 'VLLM::Worker' not in line:continue
        fields=line.split(None,3)
        if len(fields)<3 or not fields[0].isdigit():continue
        pid=int(fields[0]);match=re.search(r'VLLM::Worker_TP(\d+)\b',line)
        found.append({'host_pid':pid,'parent_host_pid':int(fields[1]),
                      'tp_rank':int(match.group(1)) if match else None,
                      'process':process_identity(pid)})
    if len(found)!=BATCH or len({r['host_pid'] for r in found})!=BATCH:
        raise ValueError(f'expected exactly two live TP workers in this container, got {len(found)}')
    ranks=[r['tp_rank'] for r in found]
    if all(r is not None for r in ranks) and sorted(ranks)!=[0,1]:
        raise ValueError(f'TP worker rank titles differ from TP2: {ranks}')
    found.sort(key=lambda r:(r['tp_rank'] if r['tp_rank'] is not None else 1000,r['host_pid']))
    for index,row in enumerate(found):row['worker_index']=index
    return found


def worker_identity_equal(before: list[dict], after: list[dict]):
    signature=lambda rows:sorted((r['host_pid'],r['process']['start_time_ticks'],r['tp_rank']) for r in rows)
    if signature(before)!=signature(after):
        raise ValueError('TP worker membership/PID start time changed during capture')


def schedstat(pid: int) -> dict:
    record={'read_start_wall_ns':time.time_ns(),'read_start_monotonic_ns':time.perf_counter_ns()}
    try:
        raw=Path(f'/proc/{pid}/schedstat').read_text().strip()
        runtime,wait,slices=map(int,raw.split())
        record.update(runtime_ns=runtime,runqueue_wait_ns=wait,timeslices=slices,raw=raw)
    except (OSError,ValueError) as exc:
        record['error']=f'{type(exc).__name__}: {exc}'
    record['read_end_wall_ns']=time.time_ns()
    return record


def collector_command(binary: Path, pid: int, seconds: int, rate: int, output: Path) -> list[str]:
    # timeout owns only this py-spy process; it never signals the target worker.
    return ['sudo','-n','timeout','--signal=TERM','--kill-after=3s',f'{seconds+15}s',
            str(binary),'record','--pid',str(pid),'--duration',str(seconds),'--rate',str(rate),
            '--format','speedscope','--threads','--idle','--nonblocking','--full-filenames',
            '--output',str(output)]


def binary_capabilities(binary: Path) -> dict:
    if not binary.is_file():raise ValueError(f'py-spy binary missing: {binary}')
    help_text=subprocess.check_output([str(binary),'record','--help'],text=True,stderr=subprocess.STDOUT,timeout=10)
    required=('--rate','--format','--threads','--idle','--nonblocking','--full-filenames')
    if any(flag not in help_text for flag in required):
        raise ValueError('installed py-spy lacks required nonblocking/threads/idle/speedscope flags')
    return {'binary':str(binary),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
            'record_help_sha256':hashlib.sha256(help_text.encode()).hexdigest(),
            'flags_available':list(required),'probe_scope':'record --help only; no process attachment'}


class PythonStackTrigger:
    """benchmark.run_batch external progress/request_finished/finish protocol."""
    def __init__(self, directory: Path, worker_rows: list[dict], binary: Path, seconds: int,
                 rate: int, after_tokens: int, validate_epoch, *, spawn=subprocess.Popen,
                 read_schedstat=schedstat):
        self.directory,self.workers,self.binary=directory,worker_rows,binary
        self.seconds,self.rate,self.after_tokens=seconds,rate,after_tokens
        self.validate_epoch,self.spawn,self.read_schedstat=validate_epoch,spawn,read_schedstat
        self.condition=threading.Condition();self.counts=[0]*BATCH
        self.closed=False;self.finished=set()
        self.record={'status':'waiting_for_all_requests_decode','collector':'py-spy Python-only speedscope',
                     'capture_seconds':seconds,'rate_hz_per_worker':rate,'trigger_after_tokens_per_request':after_tokens,
                     'nonblocking':True,'threads':True,'idle_threads_included':True,'full_filenames':True,
                     'torch_profiler_started':False,'client_timing_is_instrumented':True,
                     'performance_acceptance_eligible':False,'workers':[],
                     'schedstat_scope':'worker main thread /proc/host-PID/schedstat, snapshots enclose collector startup/exit; runnable wait excludes blocked time and is not a GC diagnosis'}
        self.thread=threading.Thread(target=self._run,name='b2-python-stacks',daemon=True)
        self.thread.start()

    def progress(self,index,count):
        with self.condition:
            self.counts[index]=count;self.condition.notify_all()

    def request_finished(self,index):
        with self.condition:
            self.finished.add(index);self.condition.notify_all()

    def _monitor(self,process,sample):
        try:
            sample['collector_exit_code']=process.wait(timeout=self.seconds+22)
        except Exception as exc:
            sample.update(error=f'{type(exc).__name__}: {exc}',collector_may_still_be_running=True)
        sample['collector_end_wall_ns']=time.time_ns()
        sample['collector_end_monotonic_ns']=time.perf_counter_ns()
        sample['after']=self.read_schedstat(sample['host_pid'])
        if 'error' not in sample['before'] and 'error' not in sample['after']:
            sample['schedstat_delta']={key:sample['after'][key]-sample['before'][key]
                                      for key in ('runtime_ns','runqueue_wait_ns','timeslices')}

    def _run(self):
        try:
            with self.condition:
                self.condition.wait_for(lambda:self.closed or self.finished or min(self.counts)>=self.after_tokens)
                if self.closed or self.finished:
                    self.record.update(status='not_started',error='a request ended before both requests reached the decode barrier')
                    return
                self.record['client_token_counts_at_trigger']=list(self.counts)
            self.record['epoch_before_attach']=self.validate_epoch()
            with self.condition:
                if self.finished:
                    self.record.update(status='not_started',error='a request finished during epoch validation')
                    return
                self.record['client_token_counts_at_launch']=list(self.counts)
            self.record.update(status='sampling',collector_launch_wall_ns=time.time_ns(),
                               collector_launch_monotonic_ns=time.perf_counter_ns())
            save(self.directory/'collector.json',self.record)
            monitors=[]
            for worker in self.workers:
                index,pid=worker['worker_index'],worker['host_pid']
                output=self.directory/f'worker-{index}.json'
                command=collector_command(self.binary,pid,self.seconds,self.rate,output)
                sample={**worker,'output':str(output),'command':command,'before':self.read_schedstat(pid)}
                self.record['workers'].append(sample)
                with (self.directory/f'worker-{index}.log').open('w') as log:
                    process=self.spawn(command,stdout=log,stderr=subprocess.STDOUT)
                sample['collector_start_wall_ns']=time.time_ns()
                sample['collector_start_monotonic_ns']=time.perf_counter_ns()
                monitor=threading.Thread(target=self._monitor,args=(process,sample),daemon=True)
                monitors.append(monitor);monitor.start()
            for monitor in monitors:monitor.join(timeout=self.seconds+24)
            if any(m.is_alive() for m in monitors):raise RuntimeError('collector monitor did not finish; target service left untouched')
            self.record['collector_end_wall_ns']=time.time_ns()
            self.record['collector_end_monotonic_ns']=time.perf_counter_ns()
            with self.condition:
                self.record['client_token_counts_at_collector_end']=list(self.counts)
                self.record['requests_finished_by_collector_end']=sorted(self.finished)
            bad=[r['worker_index'] for r in self.record['workers'] if r.get('collector_exit_code')!=0]
            if bad:raise RuntimeError(f'Python collectors failed for workers {bad}; see worker logs')
            if self.record['requests_finished_by_collector_end']:
                raise RuntimeError('collector outlived the all-request decode interval; sample retained but invalid for full B2')
            self.record['epoch_after_collectors']=self.validate_epoch()
            self.record['status']='complete'
        except Exception as exc:
            self.record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        finally:
            save(self.directory/'collector.json',self.record)

    def finish(self):
        with self.condition:
            self.closed=True;self.condition.notify_all()
        self.thread.join(timeout=self.seconds+50)
        if self.thread.is_alive():
            self.record.update(status='failed',error='Python collector controller did not finish',collector_may_still_be_running=True)
        return self.record


def sampling_health(log: str) -> dict:
    lag=[float(value) for value in re.findall(r'([0-9]+(?:\.[0-9]+)?)s behind in sampling',log)]
    errors=re.search(r'Errors:\s*(\d+)',log)
    return {'behind_in_sampling_warning':bool(lag),'behind_warning_count':len(lag),
            'maximum_reported_sampling_lag_s':max(lag) if lag else None,
            'collector_errors':int(errors.group(1)) if errors else None,
            'recorded_sampling_clock_usable_for_quantitative_time':False if lag else None,
            'sample_fractions_are_measured_wall_time':False,
            'interpretation':'sampling fell behind; nominal sample clock/weights cannot quantify real host time; use function locations only' if lag else
                             'no sampling-lag warning observed; Python sample fractions still are not direct CPU/device wall timers'}


def stack_file_summary(path: Path) -> dict:
    document=json.loads(path.read_text())
    frames=(document.get('shared') or {}).get('frames')
    profiles=document.get('profiles') or []
    main=[p for p in profiles if 'MainThread' in p.get('name','') and p.get('type')=='sampled']
    if not isinstance(frames,list) or len(main)!=1:
        raise ValueError(f'{path.name}: no unique sampled MainThread profile')
    valid=[sample for sample in main[0].get('samples',[]) if sample]
    if not valid or any(type(index) is not int or not 0<=index<len(frames)
                        for sample in valid for index in sample):
        raise ValueError(f'{path.name}: no valid nonempty main-thread stack samples')
    return {'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'sampled_thread_profiles':len(profiles),'valid_main_thread_samples':len(valid),
            'thread':main[0]['name'],'unit':main[0].get('unit'),
            'start_value':main[0].get('startValue'),'end_value':main[0].get('endValue'),
            'sampling_health':sampling_health(path.with_suffix('.log').read_text(errors='replace')),
            'scope':'nonblocking Python stack samples; not CPU or device timing'}


def preflight(http, evidence, directory: Path, container: str, model: str) -> tuple[dict,dict,dict,list[dict]]:
    service_info.local_addresses(http.base)
    info=benchmark.load_service_info(http,evidence,evidence_dir=directory,container=container,model=model)
    live=service_info.inspect_container(container)
    if info.get('container_id'):
        identity_equal(info,live)
    else:
        # /server_info can be enabled later. Bind that real HTTP config to the
        # same local Docker listener before attaching a host-PID collector.
        parsed=service_info.parse_startup(service_info.docker_logs(live))
        binding=service_info.verify_port_binding(http.base,live,parsed['server_url'])
        listing=http.json('/v1/models');service_info.verify_models(listing,parsed,model)
        def contract(value):
            sizes=value['vllm_config']['compilation_config']['decode_cudagraph_capture_request_sizes']
            return benchmark.service_contract(value,[BATCH],sizes,INPUT_TOKENS,OUTPUT_TOKENS)
        if contract(info)!=contract(parsed):raise ValueError('HTTP and Docker/startup service contracts differ')
        info={**parsed,**{k:live[k] for k in ('container_id','container_name','started_at','pid')},
              'origin':'live Docker/startup config matched structured HTTP /server_info contract',
              'endpoint_binding':binding,'model_listing':listing,'http_server_info':info}
    captures=info['vllm_config']['compilation_config']['decode_cudagraph_capture_request_sizes']
    contract=benchmark.service_contract(info,[BATCH],captures,INPUT_TOKENS,OUTPUT_TOKENS)
    if BATCH not in captures:raise ValueError('B2 must have an actual configured capture bucket 2')
    worker_rows=workers(live)
    after=service_info.inspect_container(container);identity_equal(live,after)
    return info,contract,live,worker_rows


def collector_context(case: dict, collector: dict) -> dict:
    lo,hi=collector.get('collector_launch_monotonic_ns'),collector.get('collector_end_monotonic_ns')
    if lo is None or hi is None:return {'available':False}
    rows=[]
    for request in case['requests']:
        a=benchmark.token_count_at(request['token_events'],lo)
        b=benchmark.token_count_at(request['token_events'],hi)
        rows.append({'request_index':request['request_index'],'received_at_start':a,'received_at_end':b,
                     'context_tokens_at_start':INPUT_TOKENS+max(a-1,0),
                     'context_tokens_at_end':INPUT_TOKENS+max(b-1,0),
                     'streamed_token_advance':b-a})
    return {'available':True,'collector_enclosing_monotonic_ns':[lo,hi],'per_request':rows,
            'context_tokens_min':min(r['context_tokens_at_start'] for r in rows),
            'context_tokens_max':max(r['context_tokens_at_end'] for r in rows),
            'scope':'client stream context bounds over attach/startup/exit envelope; actual sample start is not timestamped by py-spy; no fake exact per-sample device context'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url',default='http://127.0.0.1:8000')
    p.add_argument('--container',default=service_info.DEFAULT_CONTAINER)
    p.add_argument('--model',default=benchmark.DEFAULT_MODEL)
    p.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE)
    p.add_argument('--py-spy-binary',type=Path,default=DEFAULT_BINARY)
    p.add_argument('--seconds',type=int,default=2,choices=range(1,6))
    p.add_argument('--rate',type=int,default=125,choices=(125,250,1000))
    p.add_argument('--after-tokens',type=benchmark.positive,default=64)
    p.add_argument('--timeout',type=benchmark.positive,default=2400)
    p.add_argument('--service-config-evidence',type=Path)
    p.add_argument('--expect-container-id',help='optional exact ID or >=12-character prefix, checked before inference')
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--plan',action='store_true',help='local reference/command plan only; no HTTP, Docker or attachment')
    a=p.parse_args(argv)
    if a.after_tokens>=OUTPUT_TOKENS:p.error('--after-tokens must be below 4096')
    if a.expect_container_id and len(a.expect_container_id)<12:p.error('--expect-container-id needs >=12 characters')
    prompts,reference=reference_prompts(a.reference)
    if a.plan:
        print(json.dumps({'batch':BATCH,'input_tokens_each':INPUT_TOKENS,'output_tokens_each':OUTPUT_TOKENS,
             'reference':reference,'collector_commands':[collector_command(a.py_spy_binary,100+i,a.seconds,a.rate,Path(f'worker-{i}.json')) for i in range(BATCH)],
             'trigger_after_tokens_each':a.after_tokens,'performance_acceptance_eligible':False,
             'no_HTTP_Docker_process_attachment_or_directory_creation':True},indent=2))
        return 0
    capabilities=binary_capabilities(a.py_spy_binary)
    run_id='python-b2-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    root=(a.output_dir or DEPLOYMENT/'batch_decode/results'/run_id).resolve()
    root.mkdir(parents=True,exist_ok=False)
    record={'schema_version':1,'run_id':run_id,'status':'preflight','options':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            'reference':reference,'prompts':prompts,'prompt_sha256':reference['prompt_sha256'],'runs':[],
            'collector_binary':capabilities,'performance_acceptance_eligible':False,
            'limitations':['All request throughput is sampled diagnostic timing, never an optimization baseline.',
                           'Python-only nonblocking stacks can drop unreadable samples. Inclusive frame fractions overlap and are not CPU/device wall time.',
                           'Main-thread schedstat includes collector startup/exit and excludes blocked time; runqueue wait is not evidence of GC.']}
    save(root/'client-results.json',record)
    print(f'Results: {root}',flush=True)
    try:
        http=benchmark.HTTP(a.base_url,a.timeout)
        info,contract,live,worker_rows=preflight(http,a.service_config_evidence,root,a.container,a.model)
        if a.expect_container_id and not live['container_id'].startswith(a.expect_container_id):
            raise ValueError('current container ID differs from --expect-container-id; no model requests sent')
        record.update(service_info=info,service_contract=contract,service_epoch=live,host_workers=worker_rows,
                      plan={'batch_sizes':[BATCH],'capture_sizes':contract['configured_capture_request_sizes'],
                            'input_tokens':INPUT_TOKENS,'output_tokens':OUTPUT_TOKENS},status='running')
        save(root/'service-epoch.json',{'service_info':info,'service_contract':contract,'identity':live,'workers':worker_rows})
        save(root/'client-results.json',record)
        def validate_epoch():
            observed=service_info.inspect_container(a.container);identity_equal(live,observed)
            current_workers=workers(observed);worker_identity_equal(worker_rows,current_workers)
            return {'checked_at_wall_ns':time.time_ns(),'container_id':observed['container_id'],
                    'started_at':observed['started_at'],'pid':observed['pid'],'running':observed['running'],
                    'worker_identities':current_workers}
        trigger=PythonStackTrigger(root,worker_rows,a.py_spy_binary.resolve(),a.seconds,a.rate,a.after_tokens,validate_epoch)
        case=benchmark.run_batch(http,prompts,a.model,OUTPUT_TOKENS,run_id,INPUT_TOKENS,32,128,external_trigger=trigger)
        case['phase']='python_profiled';case['client_timing_is_instrumented']=True
        case['performance_acceptance_eligible']=False
        case['python_profile']=case.pop('hardware')
        case['python_profile']['client_context_envelope']=collector_context(case,case['python_profile'])
        record['runs'].append(case)
        save(root/'client-events.json',{'phase':'python_profiled','requests':case['requests']})
        record['epoch_after_full_requests']=validate_epoch()
        outputs=[Path(w['output']) for w in case['python_profile']['workers'] if Path(w['output']).exists()]
        if outputs:
            subprocess.run(['sudo','-n','chown',f'{os.getuid()}:{os.getgid()}',*map(str,outputs)],check=True,timeout=20)
        if len(outputs)!=BATCH:
            raise RuntimeError('both worker speedscope files are required; see worker logs')
        for worker in case['python_profile']['workers']:
            worker['stack_file_summary']=stack_file_summary(Path(worker['output']))
        if case['status']!='complete' or case['python_profile']['status']!='complete':
            raise RuntimeError(f'request/collector incomplete: request={case["status"]}, collector={case["python_profile"]["status"]}')
        record['status']='complete'
        print('Complete: 2 matched 4096+4096 requests; Python sample retained, timing excluded from performance acceptance.',flush=True)
    except Exception as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        print(record['error'],file=sys.stderr,flush=True)
    finally:
        record['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        save(root/'client-results.json',record)
    return 0 if record['status']=='complete' else 1

if __name__=='__main__':sys.exit(main())
