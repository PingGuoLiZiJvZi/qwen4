"""Collect bounded, nonblocking Python stacks from both live TP workers."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request
import uuid

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--seconds', type=int, default=2, help='collector duration, 1–5 seconds (default: 2)')
p.add_argument('--output-tokens', type=int, default=4096, help='sampled request output tokens (default: 4096)')
p.add_argument('--warmup-tokens', type=int, default=0, help='optional separate warmup output; 0 skips it (default: 0)')
p.add_argument('--after-token', type=int, default=2048, help='launch collectors after this many streamed tokens (default: 2048)')
p.add_argument('--rate', type=int, default=250, help='samples per second per worker (default: 250)')
p.add_argument('--reference', type=Path, default=Path(__file__).resolve().parent / 'optimization/r01-graph/probe-4096-128.json',
               help='JSON containing the fixed 4096 prompt_token_ids (default: r01 reference)')
a = p.parse_args()
if not 1 <= a.seconds <= 5:
    p.error('--seconds must be between 1 and 5')
if a.output_tokens <= 0:
    p.error('--output-tokens must be positive')
if a.warmup_tokens < 0:
    p.error('--warmup-tokens must be nonnegative; 0 skips warmup')
if not 1 <= a.after_token < a.output_tokens:
    p.error('--after-token must satisfy 1 <= after-token < output-tokens')
if a.rate <= 0:
    p.error('--rate must be positive')
deployment = Path(__file__).resolve().parent
binary = deployment / 'tools/python-profile/bin/py-spy'
if not binary.is_file():
    raise SystemExit('Install: python3 -m pip install --target deployment/tools/python-profile '
                     '-r deployment/tools/python-profile-requirements.txt')
reference = json.loads(a.reference.read_text())
prompt = reference.get('prompt_token_ids')
if not isinstance(prompt, list) or len(prompt) != 4096 or any(type(token) is not int or token < 0 for token in prompt):
    raise SystemExit(f'{a.reference} must contain exactly 4096 nonnegative integer prompt_token_ids')
top = subprocess.check_output(['sudo', '-n', 'docker', 'top', 'qwen4-bf16-tp2', '-eo', 'pid,comm'], text=True)
pids = [int(line.split()[0]) for line in top.splitlines()[1:] if 'VLLM::Worker' in line]
if len(pids) != 2:
    raise SystemExit(f'Expected exactly two TP workers, got {pids}:\n{top}')
root = deployment / 'profiles' / ('python-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
root.mkdir(parents=True)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
model = 'Qwen4-35B-A3B-Uncensored'
record = {'options': {**vars(a), 'reference': str(a.reference)}, 'host_worker_pids': pids,
          'commands': [], 'prompt_reference': str(a.reference), 'prompt_token_ids': prompt,
          'warmup_skipped': a.warmup_tokens == 0,
          'schedstat_scope': 'Read-only /proc/host-PID/schedstat of each worker main thread, enclosing collector lifetime. '
                             'Runqueue wait is time runnable but not scheduled; it is not evidence of GC, '
                             'nor all blocked time or a sum over worker threads.'}


def post(path, data):
    return opener.open(urllib.request.Request('http://127.0.0.1:8000' + path,
        data=json.dumps(data).encode(), headers={'Content-Type': 'application/json'}), timeout=2400)


def schedstat(pid):
    snapshot = {'read_start_wall_ns': time.time_ns(), 'read_start_monotonic_ns': time.perf_counter_ns()}
    try:
        raw = Path(f'/proc/{pid}/schedstat').read_text().strip()
        runtime, wait, slices = map(int, raw.split())
        snapshot.update({'runtime_ns': runtime, 'runqueue_wait_ns': wait, 'timeslices': slices, 'raw': raw})
    except (OSError, ValueError) as error:
        snapshot['error'] = f'{type(error).__name__}: {error}'
    snapshot['read_end_wall_ns'] = time.time_ns()
    return snapshot


def monitor_collector(process, sample):
    # Wait concurrently with the streaming request, so the end snapshot is
    # taken when sampling ends, not when all 4096 tokens have finished.
    sample['collector_exit_code'] = process.wait()
    sample['collector_end_wall_ns'] = time.time_ns()
    sample['after'] = schedstat(sample['host_pid'])
    if 'error' not in sample['before'] and 'error' not in sample['after']:
        sample['delta'] = {key: sample['after'][key] - sample['before'][key]
                           for key in ('runtime_ns', 'runqueue_wait_ns', 'timeslices')}


def request(name, count, collect=False):
    payload = {'model': model, 'prompt': prompt, 'add_special_tokens': False,
        'min_tokens': count, 'max_tokens': count, 'ignore_eos': True, 'temperature': 0,
        'n': 1, 'stream': True, 'stream_options': {'include_usage': True},
        'return_token_ids': True, 'cache_salt': uuid.uuid4().hex}
    started = time.perf_counter()
    events, ids, processes, logs, monitors, snapshots = [], [], [], [], [], []
    usage = None
    codes = []
    try:
        with post('/v1/completions', payload) as response:
            for raw in response:
                if not raw.startswith(b'data:'): continue
                raw = raw[5:].strip()
                if raw == b'[DONE]': break
                data = json.loads(raw)
                if data.get('error'): raise RuntimeError(data)
                if data.get('usage'): usage = data['usage']
                for choice in data.get('choices', []):
                    tokens = choice.get('token_ids')
                    if not tokens: continue
                    ids.extend(tokens)
                    events.append({'s': time.perf_counter() - started, 'wall_ns': time.time_ns(), 'n': len(tokens)})
                    if collect and not processes and len(ids) >= a.after_token:
                        record['collector_launch_wall_ns'] = time.time_ns()
                        record['collector_trigger_tokens'] = len(ids)
                        record['collector_trigger_elapsed_s'] = events[-1]['s']
                        for index, pid in enumerate(pids):
                            command = ['sudo', '-n', str(binary), 'record', '--pid', str(pid),
                                '--duration', str(a.seconds), '--rate', str(a.rate), '--format', 'speedscope',
                                '--threads', '--idle', '--nonblocking', '--full-filenames',
                                '--output', str(root / f'worker-{index}.json')]
                            record['commands'].append(command)
                            log = (root / f'worker-{index}.log').open('w')
                            logs.append(log)
                            sample = {'worker_index': index, 'host_pid': pid, 'before': schedstat(pid)}
                            snapshots.append(sample)
                            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                            processes.append(process)
                            sample['collector_start_wall_ns'] = time.time_ns()
                            monitor = threading.Thread(target=monitor_collector, args=(process, sample), daemon=True)
                            monitors.append(monitor)
                            monitor.start()
        if usage is None or usage['prompt_tokens'] != 4096 or usage['completion_tokens'] != count or len(ids) != count:
            raise RuntimeError(f'Wrong/incomplete input or output lengths: usage={usage}, received_tokens={len(ids)}')
    finally:
        try:
            codes = [process.wait(timeout=30) for process in processes]
            for monitor in monitors:
                monitor.join(timeout=2)
            if any(monitor.is_alive() for monitor in monitors):
                raise RuntimeError('Collector ended but schedstat snapshot monitor did not finish')
        finally:
            for log in logs: log.close()
            record[name] = {'usage': usage, 'events': events, 'output_token_ids': ids,
                            'collector_exit_codes': codes, 'collector_schedstat': snapshots}
            (root / 'client-results.json').write_text(json.dumps(record, indent=2))
    if any(codes): raise RuntimeError(f'Python collectors failed: {codes}; see {root}')
    print(name, {'usage': usage, 'collector_exit_codes': codes}, flush=True)


print(f'Results: {root}', flush=True)
if a.warmup_tokens:
    request('warmup', a.warmup_tokens)
request('sampled', a.output_tokens, collect=True)
subprocess.run(['sudo', '-n', 'chown', '-R', f'{os.getuid()}:{os.getgid()}', str(root)], check=True)
subprocess.run(['python3', str(deployment / 'analyze_python.py'), str(root)], check=True)
print('Python-only stacks include idle threads; no native frames or device timing. Request timing is profiled. '
      'schedstat deltas enclose collector startup/exit; runqueue wait alone does not identify GC.', flush=True)
